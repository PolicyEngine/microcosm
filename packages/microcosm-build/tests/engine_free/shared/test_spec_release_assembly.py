"""Assembling a spec country's transport build into a release build (5b · 13).

``microcosm.build.spec_release_assembly`` reads what a transport build wrote
under ``--out`` (its H5, export descriptor, calibration diagnostics, run
manifest and ``build-status.json``), as the UK national assembler reads its
candidate's outputs, and writes the release directory that
``microcosm-publish-release-build`` publishes: BE's six contract files, with
the H5 and its weights beside the build, and the results of the checks the
build and the assembly ran. The command then verifies, stages and uploads the
build. These tests use fixture build folders; no build runs, and a fake Hub
and a fake emitter take what the commands read and hand over.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from microcosm.build import (
    build_folder_staging,
    build_verification,
    release_publication,
    spec_release_assembly,
)
from microcosm.build.spec_release_assembly import (
    SpecReleaseAssemblyError,
    assemble_spec_release,
    main,
)
from microcosm.build.transport.cli import EXPORT_FILENAME
from microcosm.build.transport.compose import load_transport_spec
from microcosm.data.contract import (
    BE_REQUIRED_RELEASE_FILES,
    ReleaseContractError,
    validate_release_dir,
)
from microcosm.data.releases_record import build_folder, parse_releases_record
from test_support.microcosm_build.emitter import FakeEmitterClient
from test_support.microcosm_build.finish_commands import install_fake_commands
from test_support.microcosm_build.multi_repository_hub import MultiRepositoryHub
from test_support.microcosm_build.spec_release import (
    BUILD_COMMIT,
    BUILD_RUNTIME,
    CLEAN_CODE,
    EVIDENCE_INDEX,
    FINISHED_STAMP,
    GATE_NODES,
    HOUSEHOLD_WEIGHTS,
    STORED_CHECK_RESULTS,
    demography_references,
    run_manifest,
    stored_check_stage,
    with_calibrated_row,
    write_stored_check_stage,
    write_transport_build_folder,
)
from test_support.microcosm_build.stored_build_fixtures import (
    be_national_diagnostics,
    write_be_national_build,
)
from test_support.microcosm_build.verification_folders import (
    VerifyingCheckout,
    releases_record,
    verifying_checkout,
)

CREATED_AT = "2026-12-02T08:00:00+00:00"
#: The files BE's release contract adds to the base three, by artifact key.
ADDED_FILES = {
    "source_coverage": "source_coverage.json",
    "demographics": "demographics.json",
    "reform_validation": "reform_validation.json",
}
#: The part files the assembly writes into the build folder.
PART_FILES = ("build.check_results.json", "national_release.check_results.json")
#: The release's current build before the fixture build is uploaded.
CURRENT_BUILD = "microcosm-be-2026-chronicle-0000000-20261101T000000Z"


@pytest.fixture(scope="module")
def be_spec() -> dict:
    return load_transport_spec("be")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _part(path: Path) -> dict:
    """The one part a part file holds."""
    (part,) = _read(path)["parts"]
    return part


def _outcomes(part: Mapping) -> dict[str, dict]:
    return {
        outcome["entry"]: outcome
        for stage in part["stages"]
        for outcome in stage["outcomes"]
    }


def _expected_build(be_spec: dict, period: int = 2026) -> str:
    chronicle = be_spec["resources"]["chronicle_feed"]["source_commit"]
    return f"microcosm-be-{period}-chronicle-{chronicle[:7]}-{FINISHED_STAMP}"


def test_a_be_build_assembles_into_its_release_with_all_six_files(
    tmp_path: Path, be_spec: dict
) -> None:
    build = write_transport_build_folder(tmp_path / "out")
    releases = tmp_path / "releases"

    assembled = assemble_spec_release(
        build.path, country="be", out_dir=releases, created_at=CREATED_AT
    )

    # The build's population year picks the release, and the build is named
    # as BE's builder names it: year, Chronicle pin, when the run finished.
    assert assembled.release == "microcosm-be-2026-national"
    assert assembled.build == _expected_build(be_spec)
    assert assembled.release_dir == releases / "microcosm-be-2026-national"
    assert sorted(path.name for path in assembled.release_dir.iterdir()) == sorted(
        BE_REQUIRED_RELEASE_FILES
    )
    validate_release_dir(assembled.release_dir)
    manifest = _read(assembled.release_dir / "release_manifest.json")
    for key, filename in ADDED_FILES.items():
        assert manifest["artifacts"][key]["path"] == filename
        assert manifest["artifacts"][key]["role"] == key
        assert manifest["artifacts"][key]["sha256"] == _sha256(
            assembled.release_dir / filename
        )
    assert (manifest["release"], manifest["build"]) == (
        assembled.release,
        assembled.build,
    )
    assert manifest["default_datasets"] == {"national": "populace_be_2026"}


def test_the_dataset_and_its_weights_land_beside_the_build(tmp_path: Path) -> None:
    build = write_transport_build_folder(tmp_path / "out")

    assembled = assemble_spec_release(
        build.path, country="be", out_dir=tmp_path / "releases", created_at=CREATED_AT
    )

    # The publisher reads each declared file from the artifact root under
    # the name the manifest gives it, as for the UK's candidate H5.
    assert assembled.artifact_root == build.path
    dataset = build.path / "populace_be_2026.h5"
    assert dataset.read_bytes() == (build.path / EXPORT_FILENAME).read_bytes()
    weights = np.load(build.path / "populace_be_2026_calibration.npz")
    assert weights["household_weight"].tolist() == list(HOUSEHOLD_WEIGHTS)
    assert weights["household_id"].tolist() == [1, 2, 3]
    manifest = _read(assembled.release_dir / "release_manifest.json")
    assert manifest["artifacts"]["populace_be_2026"]["sha256"] == _sha256(dataset)
    assert manifest["artifacts"]["populace_be_2026"]["kind"] == "microdata"
    assert manifest["artifacts"]["populace_be_2026_calibration"]["sha256"] == (
        _sha256(build.path / "populace_be_2026_calibration.npz")
    )


def test_the_build_manifest_records_what_the_build_ran_on(
    tmp_path: Path, be_spec: dict
) -> None:
    build = write_transport_build_folder(tmp_path / "out")

    assembled = assemble_spec_release(
        build.path, country="be", out_dir=tmp_path / "releases", created_at=CREATED_AT
    )

    assert (assembled.release_dir / "build_manifest.json").is_file()
    manifest = _read(assembled.release_dir / "build_manifest.json")
    assert (manifest["release"], manifest["build"]) == (
        assembled.release,
        assembled.build,
    )
    code = dict(manifest["code"])
    check_parts = code.pop("check_parts")
    assert code == CLEAN_CODE
    assert check_parts == {
        part: _part(build.path / f"{part}.check_results.json")["run"]["policy_sha256"]
        for part in ("build", "national_release")
    }
    assert manifest["build_sha"] == BUILD_COMMIT[:7]
    assert manifest["runtime"] == BUILD_RUNTIME
    packages = {name: version for name, version in BUILD_RUNTIME.items()}
    python = packages.pop("python")
    assert manifest["engines"] == {
        "axiom_rules_engine": {"python": python, "packages": packages}
    }
    assert manifest["gates"]["outcomes"] == dict.fromkeys(GATE_NODES, "pass")
    assert manifest["gates"]["known_failures"] == []
    assert manifest["population_year"] == 2026
    assert (
        manifest["chronicle"]["commit"]
        == (be_spec["resources"]["chronicle_feed"]["source_commit"])
    )
    assert manifest["created_at"] == CREATED_AT
    assert manifest["spec"]["resource_hashes"] == be_spec["resource_hashes"]
    # The run manifest's start is that of the command's last pass over the
    # stored graph, not of the build, so only its key and end are recorded.
    assert set(manifest["run"]) == {"key", "finished_at"}
    assert manifest["run"]["finished_at"] == "2026-12-01T10:20:30+00:00"
    assert manifest["dataset"] == {
        "filename": "populace_be_2026.h5",
        "sha256": _sha256(build.path / EXPORT_FILENAME),
    }
    # The assembly ran the release contract's data checks and recorded that it
    # did, so upload checks only the files, their digests and the manifests.
    assert manifest["build_checks"] == {
        "schema_version": 1,
        "build": assembled.build,
        "command": "tools/assemble_spec_release_dir.py",
        "overrides": [],
    }


@pytest.fixture
def on_a_build_machine(monkeypatch) -> None:
    """Run as on a machine that can reach the Hub, with a repository that has
    switched to ``releases.json``: no pointer file is listed."""
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        release_publication, "_repository_files", lambda _repository: []
    )


@pytest.mark.usefixtures("on_a_build_machine")
def test_an_assembled_be_build_publishes_through_the_emitter(
    tmp_path: Path, be_spec: dict
) -> None:
    build = write_transport_build_folder(tmp_path / "out")
    assembled = assemble_spec_release(
        build.path, country="be", out_dir=tmp_path / "releases", created_at=CREATED_AT
    )
    client = FakeEmitterClient()
    assert assembled.release_dir.is_dir()

    outcome = release_publication.publish_release_build(
        assembled.release_dir, artifact_root=assembled.artifact_root, client=client
    )

    (request,) = client.release_requests
    assert (
        request.repository
        == be_spec["resources"]["release_contract"]["hf"]["artifact_repo"]
    )
    assert (request.release, request.build) == (assembled.release, assembled.build)
    roles = {item.name: item.role for item in request.files}
    for key, filename in ADDED_FILES.items():
        assert roles[filename] == key
    assert roles["populace_be_2026.h5"] == "dataset"
    assert roles["populace_be_2026_calibration.npz"] == "calibration_weights"
    assert outcome.published and outcome.succeeded


@pytest.mark.parametrize(
    ("folder_options", "refusal"),
    [
        ({"not_yet_produced": ["The rent ageing ruling"]}, "still owes"),
        ({"code": None}, "commit"),
        ({"code": {**CLEAN_CODE, "git_dirty": True}}, "dirty"),
        ({"code": {**CLEAN_CODE, "git_dirty": None}}, "dirty"),
        ({"code": {**CLEAN_CODE, "git_commit": "abc1234"}}, "commit"),
        ({"runtime": None}, "runtime"),
        ({"runtime": {"python": "3.13.5"}}, "microcosm-data"),
        ({"gate_outcome": "fail"}, "gate"),
        ({"period": 2024}, "microcosm-be-2024-national"),
    ],
    ids=[
        "owed-outputs",
        "no-code-record",
        "dirty-checkout",
        "unmeasured-checkout",
        "short-commit",
        "no-runtime-record",
        "no-data-package-version",
        "failed-gate",
        "year-without-a-release",
    ],
)
def test_assembly_refuses_a_build_it_cannot_publish_and_writes_nothing(
    tmp_path: Path, folder_options: dict, refusal: str
) -> None:
    build = write_transport_build_folder(tmp_path / "out", **folder_options)
    releases = tmp_path / "releases"
    before = sorted(path.name for path in build.path.iterdir())

    with pytest.raises(SpecReleaseAssemblyError, match=refusal):
        assemble_spec_release(
            build.path, country="be", out_dir=releases, created_at=CREATED_AT
        )

    assert not releases.exists() or not any(releases.iterdir())
    assert sorted(path.name for path in build.path.iterdir()) == before


def test_assembly_refuses_a_dataset_that_changed_after_the_build(
    tmp_path: Path,
) -> None:
    build = write_transport_build_folder(tmp_path / "out")
    dataset = build.path / EXPORT_FILENAME
    dataset.write_bytes(dataset.read_bytes() + b"\0")

    with pytest.raises(SpecReleaseAssemblyError, match=EXPORT_FILENAME):
        assemble_spec_release(build.path, country="be", out_dir=tmp_path / "releases")


def test_assembly_refuses_an_export_descriptor_that_changed_after_the_build(
    tmp_path: Path,
) -> None:
    # The descriptor names the weight entity whose weights the NPZ carries,
    # so it must be the one the build wrote.
    build = write_transport_build_folder(tmp_path / "out")
    descriptor_path = build.path / "export-descriptor.json"
    descriptor = _read(descriptor_path)
    descriptor["bindings"] = {"changed": "after the build"}
    descriptor_path.write_text(json.dumps(descriptor))

    with pytest.raises(SpecReleaseAssemblyError, match="export-descriptor.json"):
        assemble_spec_release(build.path, country="be", out_dir=tmp_path / "releases")


def test_assembly_refuses_a_run_manifest_that_changed_after_the_build(
    tmp_path: Path,
) -> None:
    # The run manifest decides the gate refusal and the build's name, so it
    # must be the one the build wrote, not merely a valid one.
    build = write_transport_build_folder(tmp_path / "out")
    (build.path / "manifest.json").write_bytes(
        run_manifest("be", gate_outcome="not_applicable").to_json_bytes()
    )

    with pytest.raises(SpecReleaseAssemblyError, match="manifest.json"):
        assemble_spec_release(build.path, country="be", out_dir=tmp_path / "releases")


def test_assembly_refuses_a_build_that_left_out_an_active_reference(
    tmp_path: Path,
) -> None:
    omitted = demography_references("be")[0]["name"]
    build = write_transport_build_folder(tmp_path / "out", omit_targets=[omitted])

    # The source coverage gate is a release gate: a hard-target reference the
    # build did not calibrate stops the assembly.
    with pytest.raises(SpecReleaseAssemblyError, match=omitted):
        assemble_spec_release(build.path, country="be", out_dir=tmp_path / "releases")


def test_assembly_refuses_a_build_that_calibrated_a_diagnostic(
    tmp_path: Path,
) -> None:
    build = write_transport_build_folder(tmp_path / "out")
    diagnostics_path = build.path / "calibration-diagnostics.json"
    diagnostics = _read(diagnostics_path)
    diagnostics = with_calibrated_row(diagnostics, "fpb_gross_wages_and_salaries")
    diagnostics_path.write_text(json.dumps(diagnostics))
    status_path = build.path / "build-status.json"
    status = _read(status_path)
    status["produced"]["calibration_diagnostics"]["sha256"] = _sha256(diagnostics_path)
    status_path.write_text(json.dumps(status))

    with pytest.raises(SpecReleaseAssemblyError, match="fpb.household_account"):
        assemble_spec_release(build.path, country="be", out_dir=tmp_path / "releases")


@pytest.mark.parametrize("has_diagnostics", [True, False])
def test_the_source_coverage_names_the_reference_files_the_spec_has(
    tmp_path: Path, be_spec: dict, monkeypatch, has_diagnostics: bool
) -> None:
    names = {"target_references", "holdout_references"}
    spec = be_spec
    if has_diagnostics:
        names.add("diagnostic_references")
    else:
        spec = {
            **be_spec,
            **{
                part: {
                    name: value
                    for name, value in be_spec[part].items()
                    if name != "diagnostic_references"
                }
                for part in ("resources", "resource_hashes")
            },
        }
        # NZ has diagnostics under another file name. The check must not read them.
        other = "income_diagnostic_references"
        nz = load_transport_spec("nz")
        for part in ("resources", "resource_hashes"):
            spec[part][other] = nz[part][other]
    monkeypatch.setattr(
        spec_release_assembly, "load_transport_spec", lambda _country: spec
    )
    build = write_transport_build_folder(tmp_path / "out")
    status_path = build.path / "build-status.json"
    status = _read(status_path)
    status["spec"]["resource_hashes"] = spec["resource_hashes"]
    status_path.write_text(json.dumps(status))

    assembled = assemble_spec_release(
        build.path, country="be", out_dir=tmp_path / "releases", created_at=CREATED_AT
    )

    coverage = _read(assembled.release_dir / "source_coverage.json")
    assert coverage["source_contract"]["resources"] == {
        name: be_spec["resource_hashes"][name] for name in names
    }
    families = coverage["validation_only_families"]
    assert ("fpb.household_account" in families) is has_diagnostics


@pytest.mark.parametrize("document", [None, [], "rows"])
def test_assembly_refuses_diagnostic_references_that_are_no_object(
    tmp_path: Path, be_spec: dict, monkeypatch, document: object
) -> None:
    resources = {**be_spec["resources"], "diagnostic_references": document}
    spec = {**be_spec, "resources": resources}
    monkeypatch.setattr(
        spec_release_assembly, "load_transport_spec", lambda _country: spec
    )
    build = write_transport_build_folder(tmp_path / "out")
    with pytest.raises(
        SpecReleaseAssemblyError, match="diagnostic references must be an object"
    ):
        assemble_spec_release(build.path, country="be", out_dir=tmp_path / "releases")


@pytest.mark.parametrize("shape", ["empty", "other_key", "repeated_name"])
def test_the_command_refuses_diagnostic_references_it_cannot_read(
    tmp_path: Path, be_spec: dict, monkeypatch, capsys, shape: str
) -> None:
    resources = be_spec["resources"]
    document = resources["diagnostic_references"]
    if shape == "empty":
        changed, refusal = {}, "must hold a non-empty target_references list"
    elif shape == "other_key":
        changed = {"diagnostic_references": document["target_references"]}
        refusal = "must hold a non-empty target_references list"
    else:
        name = resources["target_references"]["target_references"][0]["name"]
        changed = {
            **document,
            "target_references": [{**document["target_references"][0], "name": name}],
        }
        refusal = (
            f"{name!r} is in both target_references.json and diagnostic_references.json"
        )
    spec = {**be_spec, "resources": {**resources, "diagnostic_references": changed}}
    monkeypatch.setattr(
        spec_release_assembly, "load_transport_spec", lambda _country: spec
    )
    build = write_transport_build_folder(tmp_path / "out")
    releases = tmp_path / "releases"

    exit_code = main(
        ["--build-dir", str(build.path), "--country", "be", "--out-dir", str(releases)]
    )

    assert exit_code == 1
    error = capsys.readouterr().err
    assert error.startswith("release assembly refused: ") and refusal in error
    assert not releases.exists()


def test_assembly_refuses_a_build_of_another_spec(tmp_path: Path) -> None:
    # The release files, the build's name and the source coverage check read
    # the spec the assembler loads, so it must be the spec the build ran on.
    build = write_transport_build_folder(
        tmp_path / "out", spec_hash_changes={"target_references": "0" * 64}
    )

    with pytest.raises(SpecReleaseAssemblyError, match="target_references"):
        assemble_spec_release(build.path, country="be", out_dir=tmp_path / "releases")


def test_assembly_refuses_a_build_that_records_no_spec(tmp_path: Path) -> None:
    build = write_transport_build_folder(tmp_path / "out", record_spec=False)

    with pytest.raises(SpecReleaseAssemblyError, match="spec"):
        assemble_spec_release(build.path, country="be", out_dir=tmp_path / "releases")


def test_a_refusal_by_the_release_contract_leaves_nothing_behind(
    tmp_path: Path, monkeypatch
) -> None:
    build = write_transport_build_folder(tmp_path / "out")
    releases = tmp_path / "releases"
    before = sorted(path.name for path in build.path.iterdir())

    def refuse(release_dir, **_options):
        raise ReleaseContractError(Path(release_dir), ["fixture refusal"])

    monkeypatch.setattr(spec_release_assembly, "complete_build_checks", refuse)

    with pytest.raises(SpecReleaseAssemblyError, match="fixture refusal"):
        assemble_spec_release(build.path, country="be", out_dir=releases)

    # The staged directory, the H5 copy and the weights are all removed.
    assert list(releases.iterdir()) == []
    assert sorted(path.name for path in build.path.iterdir()) == before


def test_assembly_refuses_to_replace_an_earlier_assembly(tmp_path: Path) -> None:
    build = write_transport_build_folder(tmp_path / "out")
    releases = tmp_path / "releases"
    assembled = assemble_spec_release(build.path, country="be", out_dir=releases)
    assert (assembled.release_dir / "release_manifest.json").is_file()
    manifest = (assembled.release_dir / "release_manifest.json").read_bytes()

    with pytest.raises(SpecReleaseAssemblyError, match="already exists"):
        assemble_spec_release(build.path, country="be", out_dir=releases)

    assert (assembled.release_dir / "release_manifest.json").read_bytes() == manifest


def test_the_command_exits_one_on_a_refused_build(tmp_path: Path, capsys) -> None:
    build = write_transport_build_folder(
        tmp_path / "out", not_yet_produced=["An owed output"]
    )

    exit_code = main(
        [
            "--build-dir",
            str(build.path),
            "--country",
            "be",
            "--out-dir",
            str(tmp_path / "releases"),
        ]
    )

    assert exit_code == 1
    assert "still owes" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# The checks' results (3.1 · 16)
# ---------------------------------------------------------------------------


def test_failing_source_coverage_is_refused_and_recorded(tmp_path: Path) -> None:
    """A hard-target reference the build did not calibrate still stops the
    assembly, and is now the outcome of a check entry of its own."""
    omitted = demography_references("be")[0]["name"]
    build = write_transport_build_folder(tmp_path / "failing", omit_targets=[omitted])
    releases = tmp_path / "releases"
    before = {path.name for path in build.path.iterdir()}

    with pytest.raises(SpecReleaseAssemblyError, match=omitted) as refusal:
        assemble_spec_release(build.path, country="be", out_dir=releases)

    # No release folder, dataset or weights file: only the two part files.
    assert "source coverage" in str(refusal.value)
    assert not releases.exists()
    assert {path.name for path in build.path.iterdir()} - before == set(PART_FILES)
    assert _part(build.path / PART_FILES[0])["finished"] is True
    failed = _part(build.path / PART_FILES[1])
    assert failed["stopped_at"] == "national_release.final"
    outcome = _outcomes(failed)["be_national_source_coverage"]
    assert (outcome["status"], outcome["blocking"]) == ("failed", True)
    assert omitted in " ".join(outcome["failures"])

    passing = write_transport_build_folder(tmp_path / "passing")
    assemble_spec_release(passing.path, country="be", out_dir=releases)

    passed = _part(passing.path / PART_FILES[1])
    assert (passed["finished"], passed["stopped_at"]) == (True, None)
    assert passed["run"]["release_candidate"] is True
    assert passed["run"]["mode"] == "enforce"
    assert {
        entry: outcome["status"] for entry, outcome in _outcomes(passed).items()
    } == {"be_national_source_coverage": "passed"}


def test_a_refused_assembly_leaves_no_earlier_runs_part_files(tmp_path: Path) -> None:
    """A build made again in the same folder and refused on its own checks
    doesn't keep the release part of the build before it."""
    omitted = demography_references("be")[0]["name"]
    build = write_transport_build_folder(tmp_path / "out", omit_targets=[omitted])
    with pytest.raises(SpecReleaseAssemblyError, match="source coverage"):
        assemble_spec_release(build.path, country="be", out_dir=tmp_path / "releases")
    assert (build.path / PART_FILES[1]).exists()

    write_stored_check_stage(
        build.path, stored_check_stage(failing=["calibration_per_family_fit"])
    )
    with pytest.raises(SpecReleaseAssemblyError, match="calibration_per_family_fit"):
        assemble_spec_release(build.path, country="be", out_dir=tmp_path / "releases")
    assert (build.path / PART_FILES[0]).exists()
    assert not (build.path / PART_FILES[1]).exists()

    (build.path / STORED_CHECK_RESULTS).unlink()
    with pytest.raises(SpecReleaseAssemblyError, match=STORED_CHECK_RESULTS):
        assemble_spec_release(build.path, country="be", out_dir=tmp_path / "releases")
    assert not (build.path / PART_FILES[0]).exists()


def test_the_build_part_holds_what_the_check_node_stored(tmp_path: Path) -> None:
    build = write_transport_build_folder(tmp_path / "out")
    stored = _part(build.path / STORED_CHECK_RESULTS)

    assembled = assemble_spec_release(
        build.path, country="be", out_dir=tmp_path / "releases"
    )

    finished = _part(build.path / PART_FILES[0])
    assert (finished["part"], finished["finished"]) == ("build", True)
    # The node evaluated the build as no release candidate, and so it stays.
    assert finished["run"]["release_candidate"] is False
    assert finished["stages"][0]["outcomes"] == stored["stages"][0]["outcomes"]
    assert finished["checks_file"] == stored["checks_file"]
    assert assembled.part_results == tuple(build.path / name for name in PART_FILES)


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ("no stored results", STORED_CHECK_RESULTS),
        ("no index", EVIDENCE_INDEX),
        ("not in the index", EVIDENCE_INDEX),
        ("changed after the build", "SHA-256"),
        ("a failed blocking entry", "calibration_per_family_fit"),
        (
            "another run's settings",
            "can't be used: the build.end step.*another run release_candidate",
        ),
    ],
)
def test_assembly_refuses_a_build_whose_stored_checks_it_cannot_take(
    tmp_path: Path, change: str, refusal: str
) -> None:
    """The build's own checks are never taken as passed without the results
    its check node stored: a build from before the node stored them is
    refused too."""
    build = write_transport_build_folder(tmp_path / "out")
    releases = tmp_path / "releases"
    if change == "no stored results":
        (build.path / STORED_CHECK_RESULTS).unlink()
    elif change == "no index":
        (build.path / EVIDENCE_INDEX).unlink()
    elif change == "not in the index":
        (build.path / EVIDENCE_INDEX).write_text("{}")
    elif change == "changed after the build":
        with (build.path / STORED_CHECK_RESULTS).open("ab") as stored:
            stored.write(b" ")
    elif change == "a failed blocking entry":
        write_stored_check_stage(
            build.path, stored_check_stage(failing=["calibration_per_family_fit"])
        )
    else:
        write_stored_check_stage(build.path, stored_check_stage(release_candidate=True))

    with pytest.raises(SpecReleaseAssemblyError, match=refusal):
        assemble_spec_release(build.path, country="be", out_dir=releases)

    assert not releases.exists()
    assert not (build.path / PART_FILES[1]).exists()


# ---------------------------------------------------------------------------
# The command verifies, stages and uploads the build (3.1 · 16)
# ---------------------------------------------------------------------------


@dataclass
class ReleaseMachine:
    """A machine that runs the assembly's command, with the verification,
    staging and upload commands reading and writing one fake Hub."""

    hub: MultiRepositoryHub
    checkout: VerifyingCheckout
    repository: str
    staging_repository: str
    release: str = "microcosm-be-2026-national"
    emitters: list[FakeEmitterClient] = field(default_factory=list)

    def start_emitter(self) -> FakeEmitterClient:
        self.emitters.append(
            FakeEmitterClient(hub_files=self.hub.files, hub_api=self.hub)
        )
        return self.emitters[-1]

    def write_build(self, root: Path) -> Path:
        """A fixture build made at a commit on ``origin/main``."""
        code = {**CLEAN_CODE, "git_commit": self.checkout.on_main}
        return write_transport_build_folder(root, code=code).path

    def publish_current(self, root: Path, *, relative_error: float) -> None:
        """Publish :data:`CURRENT_BUILD` as the release's current build."""
        folder = write_be_national_build(
            root, CURRENT_BUILD, be_national_diagnostics(relative_error)
        )
        prefix = build_folder(self.release, CURRENT_BUILD)
        for path in folder.iterdir():
            self.hub.files[(self.repository, f"{prefix}/{path.name}")] = (
                path.read_bytes()
            )
        self.hub.files[(self.repository, "releases.json")] = json.dumps(
            releases_record(self.release, CURRENT_BUILD)
        ).encode()

    def record(self):
        """The release repository's ``releases.json``, or None."""
        content = self.hub.files.get((self.repository, "releases.json"))
        return None if content is None else parse_releases_record(content)

    def release_requests(self) -> list:
        return [request for item in self.emitters for request in item.release_requests]

    def bundle_requests(self) -> list:
        return [request for item in self.emitters for request in item.bundle_requests]


@pytest.fixture
def release_machine(tmp_path: Path, be_spec: dict, monkeypatch) -> ReleaseMachine:
    hub_settings = be_spec["resources"]["release_contract"]["hf"]
    machine = ReleaseMachine(
        hub=MultiRepositoryHub(tmp_path / "hub-cache"),
        checkout=verifying_checkout(tmp_path / "git"),
        repository=hub_settings["artifact_repo"],
        staging_repository=hub_settings["staging_repo"],
    )
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        build_verification,
        "huggingface_download_function",
        lambda: machine.hub.hf_hub_download,
    )
    monkeypatch.setattr(
        build_verification, "default_checkout", lambda: machine.checkout.path
    )
    monkeypatch.setattr(build_folder_staging, "_hub_api", lambda: machine.hub)
    monkeypatch.setattr(
        build_folder_staging, "_start_bundle_emitter", machine.start_emitter
    )
    monkeypatch.setattr(release_publication, "_hub_api", lambda: machine.hub)
    monkeypatch.setattr(
        release_publication, "_start_release_emitter", machine.start_emitter
    )
    monkeypatch.setattr(release_publication, "_repository_files", machine.hub.paths)
    monkeypatch.setattr(
        release_publication, "_releases_record", lambda _repository: machine.record()
    )
    return machine


def _command(build: Path, releases: Path, *options: str) -> int:
    return main(
        [
            "--build-dir",
            str(build),
            "--country",
            "be",
            "--out-dir",
            str(releases),
            *options,
        ]
    )


@pytest.mark.report_rules
def test_an_assembled_be_build_is_verified(
    tmp_path: Path, release_machine: ReleaseMachine, capsys
) -> None:
    release_machine.publish_current(tmp_path / "current", relative_error=0.04)
    build = release_machine.write_build(tmp_path / "out")

    exit_code = _command(build, tmp_path / "releases")

    printed = capsys.readouterr()
    record = json.loads(printed.out)
    assert record["failure"] is None, printed.err
    assert exit_code == 0
    folder = tmp_path / "releases" / release_machine.release
    assert record["release_dir"] == str(folder)
    results = _read(folder / "check_results.json")
    assert [part["part"] for part in results["parts"]] == [
        "build",
        "national_release",
        "national_promotion",
    ]
    assert results["parts"][:2] == [_part(build / name) for name in PART_FILES]
    report = _read(folder / "verification_report.json")
    assert (report["verdict"], report["release_candidate"]) == ("passed", True)
    assert record["verdict"] == "passed"
    assert _read(folder / "build_manifest.json")["code"]["check_parts"] == {
        part["part"]: part["run"]["policy_sha256"] for part in results["parts"][:2]
    }
    # With the two files listed, the contract checks the build's checks.
    validate_release_dir(folder)


@pytest.mark.report_rules
def test_a_passing_be_build_is_staged_and_made_current(
    tmp_path: Path, release_machine: ReleaseMachine, capsys
) -> None:
    release_machine.publish_current(tmp_path / "current", relative_error=0.04)
    build = release_machine.write_build(tmp_path / "out")

    exit_code = _command(build, tmp_path / "releases")

    # Standard output is the command's one record; no command is left to run.
    printed = capsys.readouterr()
    record = json.loads(printed.out)
    assert record["failure"] is None, printed.err
    assert exit_code == 0
    assert (record["uploaded"], record["made_current"]) == (True, True)
    assert (record["failure"], record["not_done"]) == (None, [])
    assert "publish_command" not in record and "promote_command" not in record
    (bundle,) = release_machine.bundle_requests()
    assert bundle.repository == release_machine.staging_repository
    assert bundle.run_id == record["staged_run_id"]
    staged = f"staged/{record['staged_run_id']}/verification_report.json"
    assert (release_machine.staging_repository, staged) in release_machine.hub.files
    (request,) = release_machine.release_requests()
    assert request.repository == release_machine.repository
    assert (request.release, request.build) == (
        release_machine.release,
        record["build"],
    )
    assert request.make_current is True
    entry = release_machine.record().releases[release_machine.release]
    assert entry.current == record["build"]


@pytest.mark.report_rules
def test_a_be_build_failing_its_promotion_checks_is_uploaded_and_not_made_current(
    tmp_path: Path, release_machine: ReleaseMachine, capsys
) -> None:
    # The fixture build misses its targets by 1%, ten times the current one.
    release_machine.publish_current(tmp_path / "current", relative_error=0.001)
    build = release_machine.write_build(tmp_path / "out")

    exit_code = _command(build, tmp_path / "releases")

    printed = capsys.readouterr()
    record = json.loads(printed.out)
    assert record["failure"] is None, printed.err
    assert exit_code == 1
    assert record["verdict"] == "failed"
    assert record["staged_run_id"] is not None
    assert (record["uploaded"], record["made_current"]) == (True, False)
    assert record["failure"] is None
    entry = release_machine.record().releases[release_machine.release]
    assert entry.current == CURRENT_BUILD
    assert record["build"] in entry.builds


@pytest.mark.report_rules
def test_no_staging_leaves_out_only_the_staged_bundle(
    tmp_path: Path, release_machine: ReleaseMachine, capsys
) -> None:
    release_machine.publish_current(tmp_path / "current", relative_error=0.04)
    build = release_machine.write_build(tmp_path / "out")

    exit_code = _command(build, tmp_path / "releases", "--no-staging")

    printed = capsys.readouterr()
    record = json.loads(printed.out)
    assert record["failure"] is None, printed.err
    assert exit_code == 0
    assert release_machine.bundle_requests() == []
    assert record["staged_run_id"] is None
    assert (record["verdict"], record["uploaded"], record["made_current"]) == (
        "passed",
        True,
        True,
    )


@pytest.mark.parametrize(
    "checks", [["report"], ["skip"], ["build=report"], ["build=skip", "promotion=skip"]]
)
def test_the_build_mode_must_be_enforce(tmp_path: Path, capsys, checks) -> None:
    build = write_transport_build_folder(tmp_path / "out")

    with pytest.raises(SystemExit) as stopped:
        _command(build.path, tmp_path / "releases", "--checks", *checks)

    assert stopped.value.code == 2
    assert "the build mode is enforce" in capsys.readouterr().err
    assert not (tmp_path / "releases").exists()
    assert not (build.path / PART_FILES[0]).exists()


@pytest.mark.parametrize("promotion", ["enforce", "report", "skip"])
def test_any_promotion_mode_is_given_to_verification(
    tmp_path: Path, monkeypatch, promotion: str
) -> None:
    fakes = install_fake_commands(monkeypatch)
    build = write_transport_build_folder(tmp_path / "out")

    _command(build.path, tmp_path / "releases", "--checks", f"promotion={promotion}")

    arguments = fakes.argv("verify")
    assert arguments[arguments.index("--checks") + 1 :] == [f"promotion={promotion}"]
    assert [
        arguments[index + 1]
        for index, argument in enumerate(arguments)
        if argument == "--part-results"
    ] == [str(build.path / name) for name in PART_FILES]
    assert fakes.names() == ["verify", "stage", "upload"]


def test_a_failed_step_exits_one_and_names_the_commands_not_done(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    install_fake_commands(monkeypatch, stage_exit=1, prints=True)
    build = write_transport_build_folder(tmp_path / "out")

    exit_code = _command(build.path, tmp_path / "releases")

    printed = capsys.readouterr()
    assert exit_code == 1
    record = json.loads(printed.out)
    assert (record["uploaded"], record["staged_run_id"]) == (False, None)
    assert "microcosm-stage-release-build exited 1" in printed.err
    release_dir = tmp_path / "releases" / "microcosm-be-2026-national"
    assert f"not done: microcosm-stage-release-build {release_dir}" in printed.err
    assert f"not done: microcosm-publish-release-build {release_dir}" in printed.err
