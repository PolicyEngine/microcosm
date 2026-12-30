"""The inheritance lane preserves calibration and rejects rehashed tampering."""

from __future__ import annotations

import json
import shutil
import warnings

import h5py
import numpy as np
import pytest

from microcosm.data import source_enrichment as enrichment
from microcosm.data.build_folder_manifests import (
    build_folder_release_manifest,
    rewrite_release_dir,
)
from microcosm.data.contract import (
    US_NATIONAL_RELEASE_ID,
    US_RECEIPT_DONOR_RELEASE_ID,
    US_RELEASE_DATASET_FILES,
    ReleaseContractError,
    validate_release_dir,
)
from microcosm.data.h5_enrichment import append_native_spm_role, compare_h5_enrichment
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-data")


def _write(path, payload):
    path.write_text(json.dumps(payload, sort_keys=True))


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("tables")
    parent = tmp_path / "parent.h5"
    people = pd.DataFrame(
        {
            "person_id": [1, 2, 3],
            "person_spm_unit_id": [1, 1, 2],
            "person_household_id": [1, 1, 2],
            "person_weight": [2.0, 2.0, 1.0],
            "age": [12, 16, 45],
        }
    )
    with pd.HDFStore(parent, "w") as store:
        store.put("_time_period", pd.Series([2024]), format="table")
        store.put("person", people, format="table", data_columns=True)
        for entity in ("household", "spm_unit", "tax_unit", "family", "marital_unit"):
            store.put(
                entity,
                pd.DataFrame({f"{entity}_id": [1, 2], f"{entity}_weight": [2.0, 1.0]}),
                format="table",
                data_columns=True,
            )
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    h5 = artifact_root / "populace_us_2024.h5"
    append_native_spm_role(
        parent,
        h5,
        np.array([False, True, True]),
        expected_parent_sha256=enrichment.sha256_file(parent),
    )
    release = tmp_path / "populace-us-2024-test-enrichment"
    release.mkdir()
    parent_payloads = {
        "parent_release_manifest.json": {"schema_version": 1},
        "parent_build_manifest.json": {"calibration": {"old": True}},
        "calibration_diagnostics.json": {"schema_version": 5, "targets": []},
        "us_source_coverage.json": {"schema_version": 1},
    }
    for name, payload in parent_payloads.items():
        _write(release / name, payload)
    pins = {name: enrichment.sha256_file(release / name) for name in parent_payloads}
    monkeypatch.setattr(enrichment, "PARENT_FILES", pins)
    monkeypatch.setattr(
        enrichment, "PARENT_DATASET_SHA256", enrichment.sha256_file(parent)
    )
    counts = {
        "persons_joined": 3,
        "native_spm_units": 2,
        "total_source_people": 3,
        "total_source_units": 2,
        "minor_only_units_resolved": 0,
        "classification_changed_units_vs_age_only": 1,
    }
    monkeypatch.setattr(enrichment, "EXPECTED_COUNTS", counts)
    evidence = release / enrichment.SOURCE_EVIDENCE_FILE
    evidence.write_text(
        "person_id,person_spm_unit_id,is_spm_independence_role\n1,1,False\n2,1,True\n3,2,True\n"
    )
    monkeypatch.setattr(
        enrichment, "SOURCE_EVIDENCE_SHA256", enrichment.sha256_file(evidence)
    )
    provenance = {
        **counts,
        "dataset_sha256": enrichment.PARENT_DATASET_SHA256,
        "unmatched_persons": 0,
        "adult_child_person_count_mismatch_units": 0,
        "complete_source_membership_units": 2,
        "weights_used": False,
        "ages_changed": False,
        "primitive_column": enrichment.ROLE_VARIABLE,
        "evidence_column": enrichment.EVIDENCE_COLUMN,
        "source_checks": [
            {
                "survey_year": year,
                "csv_sha256": csv_sha,
                "adult_child_person_count_mismatch_units": 0,
                **enrichment.CENSUS_ARCHIVE_PINS[year],
            }
            for year, csv_sha in enrichment.CENSUS_PERSON_PINS.items()
        ],
    }
    _write(release / enrichment.SOURCE_PROVENANCE_FILE, provenance)
    dataset = {"filename": h5.name, "sha256": enrichment.sha256_file(h5)}
    build = {
        "build_id": release.name,
        "release_type": "source_enrichment",
        "dataset": dataset,
        "code": {"git_commit": "a" * 40, "git_dirty": False},
        "calibration": {
            "mode": "inherited",
            "parent_build_id": enrichment.PARENT_BUILD_ID,
            "diagnostics_sha256": pins["calibration_diagnostics.json"],
            "diagnostics_schema_version": 5,
        },
    }
    _write(release / "build_manifest.json", build)
    report = {
        "schema_version": 1,
        "release_type": "source_enrichment",
        "operation": "add_native_spm_independent_minor_role",
        "parent": {
            "build_id": enrichment.PARENT_BUILD_ID,
            "repo_id": "policyengine/populace-us",
            "revision": enrichment.PARENT_BUILD_ID,
            "dataset_sha256": enrichment.PARENT_DATASET_SHA256,
            "calibration_diagnostics_schema_version": 5,
            "files": pins,
        },
        "dataset": dataset,
        "added_variable": {
            "name": enrichment.ROLE_VARIABLE,
            "entity": "person",
            "dtype": "bool",
            "age_gate_applied": False,
        },
        "preservation": compare_h5_enrichment(parent, h5),
        "source": {
            "person_evidence_filename": enrichment.SOURCE_EVIDENCE_FILE,
            "person_evidence_sha256": enrichment.sha256_file(evidence),
            "provenance_filename": enrichment.SOURCE_PROVENANCE_FILE,
            "provenance_sha256": enrichment.sha256_file(
                release / enrichment.SOURCE_PROVENANCE_FILE
            ),
        },
        "reconciliation": provenance,
        "compatibility": {"status": "pending"},
    }
    _write(release / enrichment.SOURCE_ENRICHMENT_FILE, report)
    manifest = {
        "schema_version": 1,
        "release_type": "source_enrichment",
        "build": {"build_id": release.name},
        "compatible_core_packages": [],
        "compatible_model_packages": [],
        "default_datasets": {"national": "dataset"},
        "artifacts": {},
    }
    for path in [
        *map(lambda name: release / name, pins),
        release / enrichment.SOURCE_ENRICHMENT_FILE,
        evidence,
        release / enrichment.SOURCE_PROVENANCE_FILE,
        h5,
    ]:
        manifest["artifacts"]["dataset" if path == h5 else path.stem] = {
            "kind": "microdata" if path == h5 else "diagnostics",
            "path": path.name,
            "repo_id": "policyengine/populace-us",
            "revision": release.name,
            "sha256": enrichment.sha256_file(path),
        }
    _write(release / "release_manifest.json", manifest)
    return release, parent, artifact_root


#: The build the build-folder candidate is, in the national release.
_BUILD = "populace-us-2024-test-enrichment"


@pytest.fixture
def build_folder_candidate(candidate, tmp_path):
    """The candidate as a build of the national release, in its build folder.

    The directory is named after the release, the H5 has the release's
    dataset file name, the parent is named as a build in the national
    release's folder, and both manifests name the release and the build.
    """
    release, parent, root = candidate
    folder_release = tmp_path / "build-folder" / US_NATIONAL_RELEASE_ID
    shutil.copytree(release, folder_release)
    folder_root = tmp_path / "build-folder-artifacts"
    folder_root.mkdir()
    h5 = folder_root / US_RELEASE_DATASET_FILES[US_NATIONAL_RELEASE_ID]
    shutil.copyfile(root / "populace_us_2024.h5", h5)
    dataset = {"filename": h5.name, "sha256": enrichment.sha256_file(h5)}
    _edit(
        folder_release,
        enrichment.SOURCE_ENRICHMENT_FILE,
        lambda report: report.update(
            dataset=dataset,
            parent=enrichment.parent_reference(
                enrichment.PARENT_BUILD_ID,
                dataset_sha256=enrichment.PARENT_DATASET_SHA256,
                files=enrichment.PARENT_FILES,
            ),
        ),
    )
    _edit(
        folder_release,
        "build_manifest.json",
        lambda build: build.update(dataset=dataset),
    )

    def tagged_details(manifest):
        manifest["build"]["built_at"] = "2026-11-10T00:00:00+00:00"
        manifest["artifacts"]["dataset"]["path"] = h5.name

    _edit(folder_release, "release_manifest.json", tagged_details)
    rewrite_release_dir(folder_release, build=_BUILD)
    return folder_release, parent, folder_root


def _edit(release, name, mutate):
    """Change one JSON file of ``release`` and reseal its artifact digest."""
    path = release / name
    payload = json.loads(path.read_text())
    mutate(payload)
    _write(path, payload)
    _refresh(release, name)


def _validate(candidate, **kwargs):
    release, parent, root = candidate
    return enrichment.validate_source_enrichment_candidate(
        release, parent_h5=parent, artifact_root=root, **kwargs
    )


def _refresh(release, filename):
    manifest_path = release / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest["artifacts"].values():
        if entry["path"] == filename:
            entry["sha256"] = enrichment.sha256_file(release / filename)
    _write(manifest_path, manifest)


def test_pending_candidate_is_valid_but_actual_release_gate_refuses(candidate):
    assert _validate(candidate)["compatibility"]["status"] == "pending"
    release, parent, root = candidate
    with pytest.raises(ReleaseContractError, match="compatibility is pending"):
        validate_release_dir(release, parent_h5=parent, artifact_root=root)


def test_requires_actual_parent_and_h5(candidate):
    release, _, root = candidate
    with pytest.raises(ReleaseContractError, match="requires parent_h5"):
        enrichment.validate_source_enrichment_candidate(
            release, parent_h5=None, artifact_root=root
        )


def test_schema_five_cannot_be_relabelled_even_with_rehashed_manifests(candidate):
    release, _, _ = candidate
    diagnostics = release / "calibration_diagnostics.json"
    _write(diagnostics, {"schema_version": 6, "targets": []})
    _refresh(release, diagnostics.name)
    with pytest.raises(ReleaseContractError, match="reviewed parent bytes"):
        _validate(candidate)


@pytest.mark.parametrize("field", ["person_weight", "person_spm_unit_id", "age"])
def test_preservation_rejects_changed_old_values(candidate, field):
    release, _, root = candidate
    h5 = root / "populace_us_2024.h5"
    with h5py.File(h5, "r+") as handle:
        table = handle["person/table"]
        row = table[0]
        row[field] += 1
        table[0] = row
    with pytest.raises(ReleaseContractError, match="exact H5 preservation failed"):
        _validate(candidate)


def test_rehashed_role_evidence_attack_still_fails_reviewed_source_pin(candidate):
    release, parent, root = candidate
    path = release / enrichment.SOURCE_EVIDENCE_FILE
    path.write_text(path.read_text().replace("1,1,False", "1,1,True"))
    h5 = root / "populace_us_2024.h5"
    with h5py.File(h5, "r+") as handle:
        table = handle["person/table"]
        row = table[0]
        row[enrichment.ROLE_VARIABLE] = True
        table[0] = row
    report_path = release / enrichment.SOURCE_ENRICHMENT_FILE
    report = json.loads(report_path.read_text())
    report["source"]["person_evidence_sha256"] = enrichment.sha256_file(path)
    report["dataset"]["sha256"] = enrichment.sha256_file(h5)
    report["preservation"] = compare_h5_enrichment(parent, h5)
    _write(report_path, report)
    _refresh(release, path.name)
    _refresh(release, report_path.name)
    with pytest.raises(
        ReleaseContractError, match="independently reviewed Census-derived"
    ):
        _validate(candidate)


def test_pending_candidate_cannot_copy_old_model_claims(candidate):
    release, _, _ = candidate
    path = release / "release_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["build"]["built_with_model_package"] = {
        "name": "policyengine-us",
        "version": "1.764.6",
    }
    manifest["compatible_model_packages"] = [
        {"name": "policyengine-us", "specifier": "==1.764.6"}
    ]
    _write(path, manifest)
    with pytest.raises(
        ReleaseContractError, match="must not claim model/Core compatibility"
    ):
        _validate(candidate)


def test_fabricated_passed_receipt_is_replayed(candidate, monkeypatch):
    release, _, _ = candidate
    report_path = release / enrichment.SOURCE_ENRICHMENT_FILE
    report = json.loads(report_path.read_text())
    receipt = release / enrichment.COMPATIBILITY_FILE
    _write(receipt, {"status": "passed"})
    report["compatibility"] = {
        "status": "passed",
        "filename": receipt.name,
        "sha256": enrichment.sha256_file(receipt),
    }
    _write(report_path, report)
    _refresh(release, report_path.name)
    calls = []

    def actual_test(*args, **kwargs):
        calls.append(kwargs)
        raise ValueError("actual country role is unavailable")

    monkeypatch.setattr(enrichment, "run_native_loader_compatibility", actual_test)
    with pytest.raises(
        ReleaseContractError, match="actual country role is unavailable"
    ):
        _validate(candidate, require_compatibility=True)
    assert calls == [{"require_wheels": True, "compatibility_wheels": ()}]


def test_unknown_release_type_cannot_fall_back_to_calibration(candidate):
    release, _, _ = candidate
    path = release / "release_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["release_type"] = "trust_parent"
    _write(path, manifest)
    with pytest.raises(ReleaseContractError, match="unknown release_type"):
        validate_release_dir(release)


def _qualify_candidate(candidate, tmp_path, monkeypatch, **claim):
    from importlib import metadata

    release, parent, root = candidate
    report = json.loads((release / enrichment.SOURCE_ENRICHMENT_FILE).read_text())
    receipt = {
        "status": "passed",
        "dataset_sha256": enrichment.sha256_file(root / report["dataset"]["filename"]),
        "packages": {
            "policyengine-us": {"version": "1.999.0"},
            "policyengine-core": {"version": "3.99.0"},
            "policyengine": {"version": "5.99.0"},
            "spm-calculator": {"version": "1.0.0"},
        },
    }
    calls = []

    def actual_test(*args, **kwargs):
        calls.append(kwargs)
        return receipt

    monkeypatch.setattr(enrichment, "run_native_loader_compatibility", actual_test)
    monkeypatch.setattr(metadata, "version", lambda name: "0.1.0")
    monkeypatch.setattr(
        enrichment, "_check_producer_source_identity", lambda code: None
    )
    output = tmp_path / "certified" / release.name
    result = enrichment.certify_source_enrichment(
        release,
        output,
        parent_h5=parent,
        artifact_root=root,
        compatibility_wheels=(tmp_path / "country.whl",),
        **claim,
    )
    assert result == output
    return output, calls


def test_annual_cut_preserves_source_enrichment_qualification(
    candidate, tmp_path, monkeypatch
):
    from test_support.microcosm_data.annual_projections import add_annual_extension

    output, calls = _qualify_candidate(candidate, tmp_path, monkeypatch)
    _, parent, root = candidate
    add_annual_extension(output, root)
    previous_calls = len(calls)
    validate_release_dir(
        output,
        parent_h5=parent,
        artifact_root=root,
        compatibility_wheels=(tmp_path / "country.whl",),
    )
    assert len(calls) == previous_calls + 1
    assert calls[-1]["require_wheels"] is True


@pytest.mark.parametrize(
    "problem", ["base_path", "extra_microdata", "missing_parent", "absent_annual"]
)
def test_annual_source_enrichment_retains_original_constraints(
    candidate, tmp_path, monkeypatch, problem
):
    from test_support.microcosm_data.annual_projections import add_annual_extension

    output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch)
    _, parent, root = candidate
    add_annual_extension(output, root)
    path = output / "release_manifest.json"
    manifest = json.loads(path.read_text())
    if problem == "base_path":
        key, artifact = next(
            (key, value)
            for key, value in manifest["artifacts"].items()
            if value["path"] == enrichment.SOURCE_EVIDENCE_FILE
        )
        manifest["artifacts"][key]["path"] = (
            f"releases/{output.name}/{artifact['path']}"
        )
    elif problem == "extra_microdata":
        manifest["artifacts"]["extra"] = {
            **manifest["artifacts"]["dataset"],
            "path": "extra.h5",
        }
        shutil.copyfile(root / "populace_us_2024.h5", output / "extra.h5")
    elif problem == "missing_parent":
        (output / "parent_build_manifest.json").unlink()
    else:
        del manifest["metadata"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError):
        enrichment.validate_source_enrichment_candidate(
            output,
            parent_h5=parent,
            artifact_root=root,
            require_compatibility=True,
            compatibility_wheels=(tmp_path / "country.whl",),
        )


def test_certification_writes_new_bundle_and_the_contract_replays(
    candidate, tmp_path, monkeypatch
):
    release, parent, root = candidate
    original_report = (release / enrichment.SOURCE_ENRICHMENT_FILE).read_bytes()
    output, calls = _qualify_candidate(candidate, tmp_path, monkeypatch)
    assert (release / enrichment.SOURCE_ENRICHMENT_FILE).read_bytes() == original_report
    assert (output / enrichment.SOURCE_EVIDENCE_FILE).read_bytes() == (
        release / enrichment.SOURCE_EVIDENCE_FILE
    ).read_bytes()
    validate_release_dir(
        output,
        parent_h5=parent,
        artifact_root=root,
        compatibility_wheels=(tmp_path / "country.whl",),
    )
    assert len(calls) == 3  # Test, staged revalidation, then the contract's replay.
    assert all(call["require_wheels"] for call in calls)


def test_certified_enrichment_lists_its_complete_build_folder_with_the_h5_once(
    build_folder_candidate, tmp_path, monkeypatch
):
    import microcosm.data.release as release_module

    _, parent, root = build_folder_candidate
    release, compatibility_calls = _qualify_candidate(
        build_folder_candidate, tmp_path, monkeypatch
    )
    wheels = (tmp_path / "country.whl",)
    calls_before_preparation = len(compatibility_calls)

    # The release contract replays this build's H5 comparison and loader
    # checks, which take the parent H5 and the tested wheels.
    prepared = release_module.prepare_build_folder_release(
        release,
        artifact_root=root,
        repository="policyengine/populace-us",
        parent_h5=parent,
        compatibility_wheels=wheels,
    )

    assert len(compatibility_calls) == calls_before_preparation + 1
    assert compatibility_calls[-1] == {
        "require_wheels": True,
        "compatibility_wheels": wheels,
    }
    assert (prepared.release, prepared.build) == (US_NATIONAL_RELEASE_ID, _BUILD)
    manifest = json.loads((release / "release_manifest.json").read_text())
    dataset = manifest["artifacts"]["dataset"]
    files = {item.name: item for item in prepared.files}
    # Each file once: the two manifests the publisher adds itself, and every
    # declared artifact, with the H5 read from the artifact root rather than
    # from a second copy beside the manifests.
    assert len(files) == len(prepared.files)
    assert set(files) == {"release_manifest.json", "build_manifest.json"} | {
        entry["path"] for entry in manifest["artifacts"].values()
    }
    assert set(files) == {path.name for path in release.iterdir() if path.is_file()} | {
        dataset["path"]
    }
    assert [name for name in files if name.endswith(".h5")] == [dataset["path"]]
    assert files[dataset["path"]].path == root / dataset["path"]
    for entry in manifest["artifacts"].values():
        assert files[entry["path"]].sha256 == entry["sha256"]
        assert files[entry["path"]].role == entry["role"]
    assert files[dataset["path"]].role == "dataset"
    assert files["build_manifest.json"].role == "build_manifest"


def test_a_build_folder_candidate_names_its_parent_as_a_build_in_a_folder(
    build_folder_candidate,
):
    report = _validate(build_folder_candidate)

    assert report["parent"] == {
        "repo_id": "policyengine/populace-us",
        "release": US_NATIONAL_RELEASE_ID,
        "build": enrichment.PARENT_BUILD_ID,
        "dataset_sha256": enrichment.PARENT_DATASET_SHA256,
        "calibration_diagnostics_schema_version": 5,
        "files": enrichment.PARENT_FILES,
    }
    assert enrichment.PARENT_RELEASE_ID == US_NATIONAL_RELEASE_ID
    release, parent, root = build_folder_candidate
    manifest = json.loads((release / "release_manifest.json").read_text())
    assert (manifest["release"], manifest["build"]) == (US_NATIONAL_RELEASE_ID, _BUILD)
    with pytest.raises(ReleaseContractError, match="compatibility is pending"):
        validate_release_dir(release, parent_h5=parent, artifact_root=root)


def test_a_tagged_candidate_keeps_naming_its_parent_by_its_tag(candidate):
    release, _, _ = candidate
    _edit(
        release,
        enrichment.SOURCE_ENRICHMENT_FILE,
        lambda report: report.update(
            parent=enrichment.parent_reference(
                enrichment.PARENT_BUILD_ID,
                dataset_sha256=enrichment.PARENT_DATASET_SHA256,
                files=enrichment.PARENT_FILES,
            )
        ),
    )

    with pytest.raises(ReleaseContractError, match="reviewed BuildP identity"):
        _validate(candidate)


def _tag_form_parent(release, root):
    _edit(
        release,
        enrichment.SOURCE_ENRICHMENT_FILE,
        lambda report: report.update(
            parent={
                "build_id": enrichment.PARENT_BUILD_ID,
                "repo_id": "policyengine/populace-us",
                "revision": enrichment.PARENT_BUILD_ID,
                "dataset_sha256": enrichment.PARENT_DATASET_SHA256,
                "calibration_diagnostics_schema_version": 5,
                "files": enrichment.PARENT_FILES,
            }
        ),
    )
    return release


def _in_the_receipt_donor_release(release, root):
    moved = release.with_name(US_RECEIPT_DONOR_RELEASE_ID)
    release.rename(moved)
    for name in ("release_manifest.json", "build_manifest.json"):
        _edit(moved, name, lambda manifest: manifest.update(release=moved.name))
    return moved


def _with_the_tagged_dataset_name(release, root):
    tagged = root / "populace_us_2024.h5"
    (root / US_RELEASE_DATASET_FILES[US_NATIONAL_RELEASE_ID]).rename(tagged)
    for name in (enrichment.SOURCE_ENRICHMENT_FILE, "build_manifest.json"):
        _edit(
            release,
            name,
            lambda payload: payload["dataset"].update(filename=tagged.name),
        )
    _edit(
        release,
        "release_manifest.json",
        lambda manifest: manifest["artifacts"]["dataset"].update(path=tagged.name),
    )
    return release


def _with_an_artifact_revision(release, root):
    _edit(
        release,
        "release_manifest.json",
        lambda manifest: manifest["artifacts"]["source_enrichment"].update(
            revision=_BUILD
        ),
    )
    return release


def _declaring_the_build_manifest(release, root):
    def declare(manifest):
        manifest["artifacts"]["build_manifest"] = {
            "kind": "evidence",
            "path": "build_manifest.json",
            "repo_id": "policyengine/populace-us",
            "role": "build_manifest",
            "sha256": enrichment.sha256_file(release / "build_manifest.json"),
        }

    _edit(release, "release_manifest.json", declare)
    return release


def _naming_another_build_in_the_build_manifest(release, root):
    _edit(
        release,
        "build_manifest.json",
        lambda build: build.update(build="populace-us-2024-another-enrichment"),
    )
    return release


def _with_a_retired_build_id(release, root):
    _edit(
        release,
        "release_manifest.json",
        lambda manifest: manifest.update(build_id=_BUILD),
    )
    return release


def _as_the_parent_build(release, root):
    for name in ("release_manifest.json", "build_manifest.json"):
        _edit(
            release,
            name,
            lambda manifest: manifest.update(build=enrichment.PARENT_BUILD_ID),
        )
    return release


def _copying_a_built_with_claim(release, root):
    _edit(
        release,
        "release_manifest.json",
        lambda manifest: manifest.update(
            built_with_model_package={"name": "policyengine-us", "version": "1.764.6"}
        ),
    )
    return release


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        (_tag_form_parent, "reviewed BuildP identity"),
        (
            _in_the_receipt_donor_release,
            f"native SPM role enrichment is a build of {US_NATIONAL_RELEASE_ID}",
        ),
        (
            _with_the_tagged_dataset_name,
            "publishes its H5 as microcosm_us_2024.h5",
        ),
        (_with_an_artifact_revision, "artifact source_enrichment pins a revision"),
        (_declaring_the_build_manifest, "publisher adds the build's manifests"),
        (_naming_another_build_in_the_build_manifest, "build manifest must name"),
        (_with_a_retired_build_id, "carries build_id"),
        (_as_the_parent_build, "requires a NEW US 2024 build"),
        (_copying_a_built_with_claim, "must not copy built-with package claims"),
    ],
)
def test_a_build_folder_candidate_refuses(build_folder_candidate, change, refusal):
    release, parent, root = build_folder_candidate

    changed = change(release, root)

    with pytest.raises(ReleaseContractError, match=refusal):
        _validate((changed, parent, root))


def _changing_a_preserved_value(release, root):
    h5 = root / US_RELEASE_DATASET_FILES[US_NATIONAL_RELEASE_ID]
    with h5py.File(h5, "r+") as handle:
        table = handle["person/table"]
        row = table[0]
        row["person_weight"] += 1
        table[0] = row
    return release


def _relabelling_the_diagnostics(release, root):
    _write(
        release / "calibration_diagnostics.json", {"schema_version": 6, "targets": []}
    )
    _refresh(release, "calibration_diagnostics.json")
    return release


def _misdeclaring_the_added_column(release, root):
    _edit(
        release,
        enrichment.SOURCE_ENRICHMENT_FILE,
        lambda report: report["added_variable"].update(dtype="int8"),
    )
    return release


def _forging_the_role_evidence(release, root):
    evidence = release / enrichment.SOURCE_EVIDENCE_FILE
    evidence.write_text(evidence.read_text().replace("1,1,False", "1,1,True"))
    _refresh(release, evidence.name)
    _edit(
        release,
        enrichment.SOURCE_ENRICHMENT_FILE,
        lambda report: report["source"].update(
            person_evidence_sha256=enrichment.sha256_file(evidence)
        ),
    )
    return release


# The checks checks.json runs as part source_enrichment, in file order.
_SOURCE_ENRICHMENT_CHECKS = (
    enrichment.check_release_layout,
    enrichment.check_parent_pins,
    enrichment.check_added_columns,
    enrichment.check_preservation,
    enrichment.check_receipt_qualification,
    enrichment.check_spm_role_evidence,
    enrichment.check_compatibility_status,
    enrichment.check_producer_identity,
)


@pytest.mark.parametrize(
    "change",
    [
        None,
        _tag_form_parent,
        _in_the_receipt_donor_release,
        _with_the_tagged_dataset_name,
        _with_an_artifact_revision,
        _declaring_the_build_manifest,
        _naming_another_build_in_the_build_manifest,
        _with_a_retired_build_id,
        _as_the_parent_build,
        _copying_a_built_with_claim,
        _changing_a_preserved_value,
        _relabelling_the_diagnostics,
        _misdeclaring_the_added_column,
        _forging_the_role_evidence,
    ],
    ids=lambda change: "unchanged" if change is None else change.__name__.strip("_"),
)
def test_the_checks_report_exactly_the_validators_failures(
    build_folder_candidate, change
):
    """Moving the validator's checks into entries changes no result: on the
    same candidate, the eight checks together report the validator's
    failures, each once."""

    release, parent, root = build_folder_candidate
    if change is not None:
        release = change(release, root)

    try:
        _validate((release, parent, root))
    except ReleaseContractError as error:
        validator_failures = error.failures
    else:
        validator_failures = []
    context = enrichment.SourceEnrichmentContext.read(
        release, parent_h5=parent, artifact_root=root
    )
    check_failures = [
        failure for check in _SOURCE_ENRICHMENT_CHECKS for failure in check(context)
    ]

    assert sorted(check_failures) == sorted(validator_failures)
    assert (change is None) == (validator_failures == [])


def test_after_the_validators_early_stop_the_checks_fail_too(build_folder_candidate):
    """An H5 inside the release folder stops the validator at once; the
    checks report the same failures and go on, so both fail. (The other
    early stop, an annual projection extension that does not validate, is
    the layout check's only failure, as it is the validator's.)"""

    release, parent, root = build_folder_candidate
    dataset = US_RELEASE_DATASET_FILES[US_NATIONAL_RELEASE_ID]
    shutil.copyfile(root / dataset, release / dataset)

    with pytest.raises(ReleaseContractError, match="release-local H5") as stopped:
        _validate((release, parent, root))
    context = enrichment.SourceEnrichmentContext.read(
        release, parent_h5=parent, artifact_root=root
    )
    check_failures = [
        failure for check in _SOURCE_ENRICHMENT_CHECKS for failure in check(context)
    ]

    assert stopped.value.failures
    assert all(failure in check_failures for failure in stopped.value.failures)


def test_certification_records_a_build_folders_built_with_packages_at_its_top_level(
    build_folder_candidate, tmp_path, monkeypatch
):
    _, parent, root = build_folder_candidate

    output, _ = _qualify_candidate(build_folder_candidate, tmp_path, monkeypatch)

    manifest = json.loads((output / "release_manifest.json").read_text())
    assert (manifest["release"], manifest["build"]) == (US_NATIONAL_RELEASE_ID, _BUILD)
    assert manifest["built_with_model_package"] == {
        "name": "policyengine-us",
        "version": "1.999.0",
    }
    assert manifest["built_with_core_package"] == {
        "name": "policyengine-core",
        "version": "3.99.0",
    }
    assert manifest["artifacts"]["source_enrichment_compatibility"] == {
        "kind": "diagnostics",
        "path": enrichment.COMPATIBILITY_FILE,
        "repo_id": "policyengine/populace-us",
        "role": "source_enrichment_compatibility",
        "sha256": enrichment.sha256_file(output / enrichment.COMPATIBILITY_FILE),
    }
    assert not any("revision" in entry for entry in manifest["artifacts"].values())
    validate_release_dir(
        output,
        parent_h5=parent,
        artifact_root=root,
        compatibility_wheels=(tmp_path / "country.whl",),
    )


@pytest.mark.parametrize("duplicate", ["identical", "different", "symlink"])
def test_release_local_h5_duplicate_is_rejected(
    candidate, tmp_path, monkeypatch, duplicate
):
    _, parent, root = candidate
    release, _ = _qualify_candidate(candidate, tmp_path, monkeypatch)
    # The unduplicated fixture passes the full gate: pending compatibility or
    # synthetic source identity must not accidentally account for rejection.
    validate_release_dir(release, parent_h5=parent, artifact_root=root)
    h5 = root / "populace_us_2024.h5"
    local = release / h5.name
    if duplicate == "symlink":
        local.symlink_to(h5)
    else:
        shutil.copyfile(h5, local)
        if duplicate == "different":
            with h5py.File(local, "r+") as handle:
                row = handle["person/table"][0]
                row["person_weight"] += 1
                handle["person/table"][0] = row
    monkeypatch.setattr(
        enrichment,
        "run_native_loader_compatibility",
        lambda *a, **kw: pytest.fail("duplicate reached compatibility probing"),
    )
    with pytest.raises(ReleaseContractError, match="release-local H5"):
        _validate((release, parent, root))


@pytest.mark.parametrize("year", [2023, 2024, 2025])
@pytest.mark.parametrize(
    "field", ["archive_sha256", "official_archive_url", "member", "income_year"]
)
def test_resealed_provenance_rejects_archive_identity_from_another_year(
    candidate, year, field
):
    other_year = 2023 if year != 2023 else 2024
    replacement = enrichment.CENSUS_ARCHIVE_PINS[other_year][field]
    _assert_resealed_archive_rejected(candidate, year, field, replacement)


@pytest.mark.parametrize("year", [2023, 2024, 2025])
def test_resealed_provenance_rejects_unpinned_archive_sha(candidate, year):
    _assert_resealed_archive_rejected(candidate, year, "archive_sha256", "0" * 64)


def _assert_resealed_archive_rejected(candidate, year, field, replacement):
    assert _validate(candidate)["compatibility"]["status"] == "pending"
    release, _, _ = candidate
    provenance_path = release / enrichment.SOURCE_PROVENANCE_FILE
    provenance = json.loads(provenance_path.read_text())
    row = next(row for row in provenance["source_checks"] if row["survey_year"] == year)
    row[field] = replacement
    _write(provenance_path, provenance)
    report_path = release / enrichment.SOURCE_ENRICHMENT_FILE
    report = json.loads(report_path.read_text())
    report["source"]["provenance_sha256"] = enrichment.sha256_file(provenance_path)
    report["reconciliation"] = provenance
    _write(report_path, report)
    _refresh(release, provenance_path.name)
    _refresh(release, report_path.name)
    with pytest.raises(
        ReleaseContractError, match=f"Census {year} pinned archive {field} differs"
    ):
        _validate(candidate)


def test_native_compatibility_requires_wheels_for_all_runtime_packages():
    with pytest.raises(ValueError, match="exact installed policyengine-us"):
        enrichment._runtime_package_identities((), require_wheels=True)


@pytest.mark.parametrize("distribution_name", ["policyengine-us", "spm-calculator"])
def test_wheel_identity_rejects_changed_installed_source(
    tmp_path, monkeypatch, distribution_name
):
    from importlib import metadata
    from zipfile import ZipFile

    package = tmp_path / "pkg"
    package.mkdir()
    (package / "module.py").write_text("VALUE = 2\n")
    normalized = distribution_name.replace("-", "_")
    wheel = tmp_path / f"{normalized}-1.0-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr(
            f"{normalized}-1.0.dist-info/METADATA",
            f"Name: {distribution_name}\nVersion: 1.0\n",
        )
        archive.writestr("pkg/module.py", "VALUE = 1\n")

    class Installed:
        version = "1.0"
        files = ["pkg/module.py"]

        def read_text(self, name):
            return None

        def locate_file(self, relative):
            return tmp_path / relative

    monkeypatch.setattr(metadata, "distribution", lambda name: Installed())
    with pytest.raises(ValueError, match="installed source differs from wheel"):
        enrichment._runtime_package_identities((wheel,), require_wheels=False)


def test_three_wheels_cannot_omit_calculator(tmp_path, monkeypatch):
    monkeypatch.setattr(enrichment, "_wheel_files", lambda path: (path.stem, "1.0", {}))
    wheels = tuple(
        tmp_path / f"{name}.whl"
        for name in ("policyengine-us", "policyengine-core", "policyengine")
    )
    with pytest.raises(ValueError, match="spm-calculator wheels"):
        enrichment._runtime_package_identities(wheels, require_wheels=True)


def test_registered_native_role_is_owned_by_calculator_wheel(tmp_path, monkeypatch):
    import importlib
    from importlib import metadata
    from types import SimpleNamespace

    monkeypatch.setattr(
        metadata,
        "distribution",
        lambda name: SimpleNamespace(locate_file=lambda relative: tmp_path / relative),
    )
    imported = []

    def module(name):
        imported.append(name)
        return SimpleNamespace(__file__=str(tmp_path / name / "__init__.py"))

    monkeypatch.setattr(importlib, "import_module", module)
    paths = {
        "country_loader": tmp_path / "policyengine_us/data/dataset_schema.py",
        "wrapper_loader": tmp_path / "policyengine/tax_benefit_models/us/datasets.py",
        "native_role": tmp_path / "spm_calculator/policyengine_adapter.py",
    }
    enrichment._check_loaded_source_ownership(paths)
    assert set(imported) == {
        "policyengine_us",
        "policyengine_core",
        "policyengine",
        "spm_calculator",
    }
    # A same-named country class or source outside the verified calculator is
    # not the production calculator-owned primitive.
    for replacement in (
        tmp_path / "policyengine_us/native_role.py",
        tmp_path / "unverified_calculator/policyengine_adapter.py",
    ):
        with pytest.raises(ValueError, match="native_role.*spm-calculator wheel"):
            enrichment._check_loaded_source_ownership(
                paths | {"native_role": replacement}
            )


def test_evidence_tier_cannot_bypass_enrichment_gate(candidate):
    from microcosm.data.contract import validate_evidence_release_dir

    release, _, _ = candidate
    with pytest.raises(ReleaseContractError, match="evidence tier does not accept"):
        validate_evidence_release_dir(release)


def test_core_probe_rejects_silently_discarded_native_input(candidate, monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    import pandas as pd

    _, _, root = candidate
    with pd.HDFStore(root / "populace_us_2024.h5", "r") as store:
        tables = {
            entity: store[entity]
            for entity in (
                "person",
                "household",
                "tax_unit",
                "spm_unit",
                "family",
                "marital_unit",
            )
        }
    for entity in ("tax_unit", "family", "marital_unit"):
        tables["person"][f"person_{entity}_id"] = tables["person"][
            "person_household_id"
        ]
    calls = []

    class IgnoresInput:
        def __init__(self, dataset):
            calls.append(dataset)
            self.dataset = dataset

        def calculate(self, variable, year):
            return np.zeros(len(self.dataset.person), dtype=bool)

    fake_country = ModuleType("policyengine_us")
    fake_country.Microsimulation = IgnoresInput
    fake_data = ModuleType("policyengine_us.data")
    fake_data.USSingleYearDataset = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, "policyengine_us", fake_country)
    monkeypatch.setitem(sys.modules, "policyengine_us.data", fake_data)
    with pytest.raises(ValueError, match="discarded the supplied native person role"):
        enrichment._check_native_input_precedence(SimpleNamespace(**tables))
    assert len(calls) == 2
    assert all(len(dataset.person) == 2 for dataset in calls)
    assert all(
        dataset.person["person_spm_unit_id"].tolist() == [1, 1] for dataset in calls
    )


def test_producer_identity_rejects_fabricated_clean_commit():
    code = {
        "git_commit": "0" * 40,
        "git_dirty": False,
        "source_files_sha256": {
            name: "a" * 64 for name in enrichment.PRODUCER_SOURCE_FILES
        },
    }
    with pytest.raises(ValueError, match="cannot be authenticated"):
        enrichment._check_producer_source_identity(code)


def test_producer_identity_rejects_uncommitted_source_mutation(tmp_path, monkeypatch):
    import hashlib
    import subprocess
    from types import SimpleNamespace

    root = _TEST_PATHS.repository
    commit = "a" * 40
    sources = {
        name: (root / name).read_bytes() for name in enrichment.PRODUCER_SOURCE_FILES
    }
    for name, content in sources.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    changed = tmp_path / enrichment.PRODUCER_SOURCE_FILES[0]
    changed.write_bytes(changed.read_bytes() + b"\n# uncommitted source edit\n")
    code = {
        "git_commit": commit,
        "git_dirty": False,
        "source_files_sha256": {
            name: hashlib.sha256(content).hexdigest()
            for name, content in sources.items()
        },
    }

    def git_result(args, **kwargs):
        if args[1:] == ["rev-parse", "--show-toplevel"]:
            return SimpleNamespace(stdout=str(tmp_path).encode())
        if args[1] == "rev-parse":
            return SimpleNamespace(stdout=commit.encode())
        return SimpleNamespace(stdout=sources[args[2].split(":", 1)[1]])

    monkeypatch.setattr(subprocess, "run", git_result)
    with pytest.raises(ValueError, match="checkout source differs"):
        enrichment._check_producer_source_identity(code)


DECLARED_RANGE = "policyengine-us>=1.999.0,<2"
DECLARED_BY = "PolicyEngine data release owner"
DECLARED_ENTRY = {
    "name": "policyengine-us",
    "specifier": ">=1.999.0,<2",
    "basis": enrichment.PUBLISHER_CLAIM_BASIS,
    "declared_by": DECLARED_BY,
}


#: What a certification that declares DECLARED_RANGE records it measured: the
#: tested version alone (microcosm#1034).
MEASURED_RECORD = {
    "model": {"specifier": ">=1.999.0,<2", "measured_versions": ["1.999.0"]}
}


def _declare(**overrides):
    return {
        "compatible_model_specifier": DECLARED_RANGE,
        "compatibility_claim_declared_by": DECLARED_BY,
        **overrides,
    }


def _certified(output):
    return (
        json.loads((output / "release_manifest.json").read_text()),
        json.loads((output / enrichment.SOURCE_ENRICHMENT_FILE).read_text()),
    )


def test_default_certification_pins_the_tested_version_and_declares_nothing(
    candidate, tmp_path, monkeypatch
):
    output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch)
    manifest, report = _certified(output)
    assert manifest["compatible_model_packages"] == [
        {"name": "policyengine-us", "specifier": "==1.999.0"}
    ]
    assert manifest["compatible_core_packages"] == [
        {"name": "policyengine-core", "specifier": "==3.99.0"}
    ]
    assert "publisher_claims" not in report["compatibility"]


def test_declared_model_range_is_emitted_verbatim_and_replayed_by_the_contract(
    candidate, tmp_path, monkeypatch
):
    release, parent, root = candidate
    output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch, **_declare())
    manifest, report = _certified(output)
    assert manifest["compatible_model_packages"] == [DECLARED_ENTRY]
    assert report["compatibility"]["publisher_claims"] == {"model": DECLARED_ENTRY}
    # The claim widens the binding; it never restates what was measured.
    assert manifest["build"]["built_with_model_package"] == {
        "name": "policyengine-us",
        "version": "1.999.0",
    }
    assert manifest["compatible_core_packages"] == [
        {"name": "policyengine-core", "specifier": "==3.99.0"}
    ]
    validate_release_dir(
        output,
        parent_h5=parent,
        artifact_root=root,
        compatibility_wheels=(tmp_path / "country.whl",),
    )


@pytest.mark.parametrize(
    ("specifier", "message"),
    [
        ("policyengine-us>=2.0,<3", "excludes the tested policyengine-us version"),
        ("policyengine-uk>=1.999.0,<2", "declares compatibility for the built-with"),
        ("policyengine-us>=1.999.0", "reaches 2.0.0 and beyond"),
        ("policyengine-us>=1.999.0,!=99999", "reaches 2.0.0 and beyond"),
        ("policyengine-us>=1.999.0,<99998", "reaches 2.0.0 and beyond"),
        # Excluding exactly the next major walks past that probe while still
        # certifying every release after it, which the far-future probe catches.
        ("policyengine-us>=1.999.0,!=2.0.0", "still admits 99999.0.0"),
        # Bounded above and open below: it covers the tested version and every
        # release that ever preceded it, back to the first.
        ("policyengine-us<2", "must also state a lower bound"),
        ("policyengine-us", "needs a PEP 440 specifier"),
        ("policyengine-us[us]>=1.999.0,<2", "bare name and specifier"),
        (
            'policyengine-us>=1.999.0,<2; python_version>"3"',
            "bare name and specifier",
        ),
        (
            "policyengine-us@https://example.invalid/pe.whl",
            "bare name and specifier",
        ),
        ("policyengine-us>=oops", "is not a PEP 508 requirement"),
    ],
)
def test_certification_refuses_an_unsound_claim(
    candidate, tmp_path, monkeypatch, specifier, message
):
    with pytest.raises(ValueError, match=message):
        _qualify_candidate(
            candidate,
            tmp_path,
            monkeypatch,
            **_declare(compatible_model_specifier=specifier),
        )


@pytest.mark.parametrize("specifier", [None, "", "   ", ","])
def test_a_report_claim_without_a_usable_specifier_is_refused(specifier):
    """The entry builder shares the parser's rules, reached from the report side.

    A claim read back out of a certified report never passes through
    :func:`parse_compatibility_claim_requirement`, so the one specifier
    validator has to hold on this path too.
    """
    with pytest.raises(ValueError, match="needs a PEP 440 specifier|must constrain"):
        enrichment.compatibility_claim_entry(
            specifier,
            package="policyengine-us",
            version="1.999.0",
            declared_by=DECLARED_BY,
        )


def test_a_whole_major_range_is_accepted_on_purpose():
    """`>=2.0.1,<3` is bounded at the next major, and the guard allows it.

    Not an oversight and not a probe that missed: the tooling's line is the next
    major version, while the runbook recommends bounding at the next minor. A
    reader who finds this range certified is looking at a deliberate ceiling.
    """
    assert enrichment.compatibility_claim_entry(
        ">=2.0.1,<3",
        package="policyengine-us",
        version="2.0.1",
        declared_by=DECLARED_BY,
    ) == {
        "name": "policyengine-us",
        "specifier": ">=2.0.1,<3",
        "basis": enrichment.PUBLISHER_CLAIM_BASIS,
        "declared_by": DECLARED_BY,
    }


@pytest.mark.parametrize(
    "specifier", [">=2.0.1,<2.1", "~=2.0.1", "==2.0.*", ">=2.0.1,<3"]
)
def test_a_bounded_claim_over_a_2_0_1_build_is_accepted(specifier):
    assert (
        enrichment.compatibility_claim_entry(
            specifier,
            package="policyengine-us",
            version="2.0.1",
            declared_by=DECLARED_BY,
        )["specifier"]
        == specifier
    )


@pytest.mark.parametrize(
    "specifier",
    [
        ">=2.0.1",
        ">=2.0.1,<3.0.1",
        # Excludes the next major by name, and certifies 4.x and 5.x anyway.
        ">=2.0.1,!=3.0.0",
        # Bounded above, open below: it certifies every release back to the
        # first one ever made, including versions predating the loader path
        # certification measures.
        "<2.1",
        "<=2.0.5",
    ],
)
def test_an_unbounded_claim_over_a_2_0_1_build_is_refused(specifier):
    with pytest.raises(
        ValueError,
        match="reaches 3.0.0|still admits 99999.0.0|must also state a lower bound",
    ):
        enrichment.compatibility_claim_entry(
            specifier,
            package="policyengine-us",
            version="2.0.1",
            declared_by=DECLARED_BY,
        )


@pytest.mark.parametrize(
    ("specifier", "admits"),
    [
        # Excludes the next major and the far-future probe by name, and
        # certifies 4.x and 5.x anyway.
        (">=2.0.1,!=3.0.0,!=99999.0.0", "5.0"),
        # The exact mirror below: excludes the zero probe by name, and
        # certifies the 0.x releases the lower bound exists to keep out.
        ("<2.1,!=0", "0.9.0"),
    ],
)
def test_the_documented_probe_residue_is_still_exactly_that(specifier, admits):
    """Characterization: probes bound a claim, they do not prove one bounded.

    The runbook says a specifier that names the probe versions and excludes
    them passes while admitting others, above and below alike. Pinning both
    mirrors keeps that sentence honest and stops the residue widening past
    what is written down. Passes before and after the lower-bound probe; it
    describes the guard's stated limit rather than a change to it.
    """
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    assert (
        enrichment.compatibility_claim_entry(
            specifier,
            package="policyengine-us",
            version="2.0.1",
            declared_by=DECLARED_BY,
        )["specifier"]
        == specifier
    )
    assert Version(admits) in SpecifierSet(specifier)


def test_the_lower_bound_probe_sits_at_the_tested_version_epoch():
    """A claim may mix epochs, and only a probe at the tested epoch catches it.

    `>=2.0.1,<1!2.1` over a `1!2.0.1` build is open below within epoch 1 — it
    admits `1!0` — while excluding a bare `Version("0")`, which sorts under
    every epoch-1 release. A probe at plain zero would accept it. (`<1!2.1` on
    its own is refused either way, so it is not the case that pins the carry.)
    """
    with pytest.raises(ValueError, match="must also state a lower bound"):
        enrichment.compatibility_claim_entry(
            ">=2.0.1,<1!2.1",
            package="policyengine-us",
            version="1!2.0.1",
            declared_by=DECLARED_BY,
        )
    assert (
        enrichment.compatibility_claim_entry(
            ">=1!2.0.1,<1!2.1",
            package="policyengine-us",
            version="1!2.0.1",
            declared_by=DECLARED_BY,
        )["specifier"]
        == ">=1!2.0.1,<1!2.1"
    )


@pytest.mark.parametrize(
    ("specifier", "accepted"),
    [
        # A prerelease sorts below its own release, so the ranges written the
        # usual way exclude the build they were written for. Not a prerelease
        # exclusion: `packaging` matches prereleases by default, following
        # PEP 440's recommendation, and `SpecifierSet.contains` says so.
        (">=2.0.1,<2.1", False),
        ("~=2.0.1", False),
        # Naming the prerelease, or matching the series with a prefix, works.
        (">=2.0.1rc1,<2.1", True),
        ("==2.0.*", True),
        # And the default pin certification writes with no options always does.
        ("==2.0.1rc1", True),
    ],
)
def test_a_prerelease_build_takes_a_range_only_if_the_range_reaches_it(
    specifier, accepted
):
    """Characterization: what a claim over a prerelease build can say.

    Pins the behaviour the runbook now describes. Both outcomes are ordering,
    not a prerelease rule, so a `packaging` release that changed either would
    fail here rather than silently rewrite the runbook.
    """

    def claim():
        return enrichment.compatibility_claim_entry(
            specifier,
            package="policyengine-us",
            version="2.0.1rc1",
            declared_by=DECLARED_BY,
        )

    if accepted:
        assert claim()["specifier"] == specifier
    else:
        with pytest.raises(ValueError, match="excludes the tested"):
            claim()


@pytest.mark.parametrize("declared_by", [None, "   ", "x" * 201, "two\nlines"])
def test_claim_must_record_an_accountable_declarer(
    candidate, tmp_path, monkeypatch, declared_by
):
    with pytest.raises(ValueError, match="who declared it|accountable for it"):
        _qualify_candidate(
            candidate,
            tmp_path,
            monkeypatch,
            **_declare(compatibility_claim_declared_by=declared_by),
        )


def test_declarer_without_a_specifier_is_refused(candidate, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="accountable for it"):
        _qualify_candidate(
            candidate,
            tmp_path,
            monkeypatch,
            **_declare(compatible_model_specifier=None),
        )


def test_manifest_widened_after_certification_has_no_declaration_to_stand_on(
    candidate, tmp_path, monkeypatch
):
    output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch)
    _, parent, root = candidate
    path = output / "release_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["compatible_model_packages"] = [DECLARED_ENTRY]
    _write(path, manifest)
    with pytest.raises(
        ReleaseContractError, match="must pin exactly the tested version unless"
    ):
        enrichment.validate_source_enrichment_candidate(
            output,
            parent_h5=parent,
            artifact_root=root,
            require_compatibility=True,
            compatibility_wheels=(tmp_path / "country.whl",),
        )


def test_manifest_must_match_the_claim_the_report_declares(
    candidate, tmp_path, monkeypatch
):
    output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch, **_declare())
    _, parent, root = candidate
    path = output / "release_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["compatible_model_packages"] = [
        {**DECLARED_ENTRY, "specifier": ">=1.999.0,<3"}
    ]
    _write(path, manifest)
    with pytest.raises(ReleaseContractError, match="must match the declared publisher"):
        enrichment.validate_source_enrichment_candidate(
            output,
            parent_h5=parent,
            artifact_root=root,
            require_compatibility=True,
            compatibility_wheels=(tmp_path / "country.whl",),
        )


def test_report_claim_widened_after_certification_is_revalidated(
    candidate, tmp_path, monkeypatch
):
    output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch, **_declare())
    _, parent, root = candidate
    unbounded = {**DECLARED_ENTRY, "specifier": ">=1.999.0"}
    report_path = output / enrichment.SOURCE_ENRICHMENT_FILE
    report = json.loads(report_path.read_text())
    report["compatibility"]["publisher_claims"]["model"] = unbounded
    _write(report_path, report)
    manifest_path = output / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["compatible_model_packages"] = [unbounded]
    _write(manifest_path, manifest)
    _refresh(output, enrichment.SOURCE_ENRICHMENT_FILE)
    with pytest.raises(ReleaseContractError, match="reaches 2.0.0 and beyond"):
        enrichment.validate_source_enrichment_candidate(
            output,
            parent_h5=parent,
            artifact_root=root,
            require_compatibility=True,
            compatibility_wheels=(tmp_path / "country.whl",),
        )


def test_report_claim_that_constrains_nothing_is_refused(
    candidate, tmp_path, monkeypatch
):
    """``,`` parses as an empty specifier set, so the validator refuses it."""
    output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch, **_declare())
    _, parent, root = candidate
    empty = {**DECLARED_ENTRY, "specifier": ","}
    report_path = output / enrichment.SOURCE_ENRICHMENT_FILE
    report = json.loads(report_path.read_text())
    report["compatibility"]["publisher_claims"]["model"] = empty
    _write(report_path, report)
    manifest_path = output / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["compatible_model_packages"] = [empty]
    _write(manifest_path, manifest)
    _refresh(output, enrichment.SOURCE_ENRICHMENT_FILE)
    with pytest.raises(ReleaseContractError, match="must constrain the version"):
        enrichment.validate_source_enrichment_candidate(
            output,
            parent_h5=parent,
            artifact_root=root,
            require_compatibility=True,
            compatibility_wheels=(tmp_path / "country.whl",),
        )


@pytest.mark.parametrize(
    "claims",
    [
        [],
        {},
        {"bogus": DECLARED_ENTRY},
        "model",
        # Core is not a field a publisher may widen, so a forged core claim is
        # refused rather than honoured: origin/main pinned Core unconditionally.
        {"core": {**DECLARED_ENTRY, "name": "policyengine-core"}},
        {"model": DECLARED_ENTRY, "core": DECLARED_ENTRY},
    ],
)
def test_malformed_publisher_claims_block_certification_readback(
    candidate, tmp_path, monkeypatch, claims
):
    output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch, **_declare())
    _, parent, root = candidate
    report_path = output / enrichment.SOURCE_ENRICHMENT_FILE
    report = json.loads(report_path.read_text())
    report["compatibility"]["publisher_claims"] = claims
    _write(report_path, report)
    _refresh(output, enrichment.SOURCE_ENRICHMENT_FILE)
    with pytest.raises(ReleaseContractError, match="publisher_claims must map"):
        enrichment.validate_source_enrichment_candidate(
            output,
            parent_h5=parent,
            artifact_root=root,
            require_compatibility=True,
            compatibility_wheels=(tmp_path / "country.whl",),
        )


def test_pending_candidate_cannot_declare_a_publisher_claim(candidate):
    release, _, _ = candidate
    path = release / enrichment.SOURCE_ENRICHMENT_FILE
    report = json.loads(path.read_text())
    report["compatibility"]["publisher_claims"] = {"model": DECLARED_ENTRY}
    _write(path, report)
    _refresh(release, enrichment.SOURCE_ENRICHMENT_FILE)
    with pytest.raises(
        ReleaseContractError, match="pending source enrichment must not declare"
    ):
        _validate(candidate)


def test_declared_range_certifies_a_later_patch_for_both_readers(
    candidate, tmp_path, monkeypatch
):
    """The point of the range: the consumers accept a version it covers."""
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    from microcosm.data.loader import _package_certification

    output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch, **_declare())
    manifest, _ = _certified(output)
    # The loader reads a build in its own folder, whose release manifest
    # carries the built-with packages at its top level.
    certification = _package_certification(
        build_folder_release_manifest(
            manifest, release=US_NATIONAL_RELEASE_ID, build=output.name
        ),
        field="compatible_model_packages",
        package_name="policyengine-us",
        built_field="built_with_model_package",
        release_id=output.name,
    )
    assert certification.specifiers == (">=1.999.0,<2",)
    assert certification.built_version == "1.999.0"

    def wrapper_specifier_matches(version, specifier):
        # policyengine.provenance.manifest._specifier_matches, mirrored.
        return Version(version) in SpecifierSet(specifier)

    claim = manifest["compatible_model_packages"][0]["specifier"]
    assert wrapper_specifier_matches("1.999.1", claim)
    assert wrapper_specifier_matches("1.999.0", claim)
    assert not wrapper_specifier_matches("2.0.0", claim)


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--compatible-model-specifier", DECLARED_RANGE], "declared together"),
        (["--compatibility-claim-declared-by", DECLARED_BY], "declared together"),
        (
            [
                "--compatible-model-specifier",
                DECLARED_RANGE,
                "--compatibility-claim-declared-by",
                DECLARED_BY,
            ],
            "applies to --certify",
        ),
    ],
)
def test_cli_refuses_a_half_declared_or_uncertified_claim(
    candidate, capsys, argv, message
):
    release, parent, root = candidate
    with pytest.raises(SystemExit):
        enrichment.main(
            [
                "--release-dir",
                str(release),
                "--parent-h5",
                str(parent),
                "--artifact-root",
                str(root),
                *argv,
            ]
        )
    assert message in capsys.readouterr().err


def test_cli_certify_declares_the_claim_it_was_given(
    candidate, tmp_path, monkeypatch, capsys
):
    from importlib import metadata

    release, parent, root = candidate
    monkeypatch.setattr(
        enrichment,
        "run_native_loader_compatibility",
        lambda *args, **kwargs: {
            "status": "passed",
            "dataset_sha256": enrichment.sha256_file(root / "populace_us_2024.h5"),
            "packages": {
                "policyengine-us": {"version": "1.999.0"},
                "policyengine-core": {"version": "3.99.0"},
                "policyengine": {"version": "5.99.0"},
                "spm-calculator": {"version": "1.0.0"},
            },
        },
    )
    monkeypatch.setattr(metadata, "version", lambda name: "0.1.0")
    monkeypatch.setattr(
        enrichment, "_check_producer_source_identity", lambda code: None
    )
    output = tmp_path / "certified" / release.name
    assert (
        enrichment.main(
            [
                "--certify",
                "--release-dir",
                str(release),
                "--output-dir",
                str(output),
                "--parent-h5",
                str(parent),
                "--artifact-root",
                str(root),
                "--compatibility-wheel",
                str(tmp_path / "country.whl"),
                "--compatible-model-specifier",
                DECLARED_RANGE,
                "--compatibility-claim-declared-by",
                DECLARED_BY,
            ]
        )
        == 0
    )
    # The verdict carries what the declared range was measured against
    # (microcosm#1034), as validation and the publisher's preflight do.
    assert json.loads(capsys.readouterr().out) == {
        "certified_bundle": str(output),
        "published": False,
        "claim_measurement": MEASURED_RECORD,
    }
    manifest, report = _certified(output)
    assert manifest["compatible_model_packages"] == [DECLARED_ENTRY]
    assert report["compatibility"]["publisher_claims"] == {"model": DECLARED_ENTRY}


def test_the_certify_cli_reports_a_narrowing_it_just_caused(
    candidate, tmp_path, monkeypatch, capsys
):
    """The run that narrows says so in its verdict, not only in a warning.

    Its `RuntimeWarning` is the live signal, and it is the one thing this
    reporting path cannot rely on: stderr under CI, or nothing at all under
    `PYTHONWARNINGS=ignore`. All three verdicts carry the record, so whatever
    captures stdout has it too.
    """
    _, parent, root = candidate
    declared, _ = _qualify_candidate(candidate, tmp_path, monkeypatch, **_declare())
    capsys.readouterr()
    output = tmp_path / "recertified-cli" / declared.name
    with pytest.warns(RuntimeWarning, match="narrows the policyengine-us"):
        assert (
            enrichment.main(
                [
                    "--certify",
                    "--release-dir",
                    str(declared),
                    "--output-dir",
                    str(output),
                    "--parent-h5",
                    str(parent),
                    "--artifact-root",
                    str(root),
                    "--compatibility-wheel",
                    str(tmp_path / "country.whl"),
                ]
            )
            == 0
        )
    assert json.loads(capsys.readouterr().out) == {
        "certified_bundle": str(output),
        "published": False,
        "narrowed_claims": NARROWED_RECORD,
    }


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        ([], {}),
        ("not a mapping", {}),
        ({}, {}),
        ({"compatibility": 3}, {}),
        ({"compatibility": {}}, {}),
        ({"compatibility": {"narrowed_claims": [1, 2]}}, {}),
        ({"compatibility": {"narrowed_claims": "model"}}, {}),
        ({"compatibility": {"narrowed_claims": {"model": {}}}}, {"model": {}}),
    ],
)
def test_both_narrowing_readers_agree_on_what_counts_as_a_record(
    tmp_path, report, expected
):
    """One tolerance, so the three verdicts cannot disagree about one bundle.

    The validation path has the report in hand and the publisher paths read it
    off disk; if they applied different rules, a malformed record would show up
    in one verdict and not the others.
    """
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / enrichment.SOURCE_ENRICHMENT_FILE).write_text(json.dumps(report))
    assert enrichment._narrowed_claims(report) == expected
    assert enrichment.recorded_narrowed_claims(bundle) == expected


def test_core_stays_pinned_when_the_model_range_is_declared(
    candidate, tmp_path, monkeypatch
):
    output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch, **_declare())
    manifest, report = _certified(output)
    assert manifest["compatible_core_packages"] == [
        {"name": "policyengine-core", "specifier": "==3.99.0"}
    ]
    assert set(report["compatibility"]["publisher_claims"]) == {"model"}


def test_parenthesised_requirement_records_the_bare_specifier(
    candidate, tmp_path, monkeypatch
):
    output, _ = _qualify_candidate(
        candidate,
        tmp_path,
        monkeypatch,
        **_declare(compatible_model_specifier="policyengine-us (>=1.999.0,<2)"),
    )
    manifest, _ = _certified(output)
    assert manifest["compatible_model_packages"] == [DECLARED_ENTRY]


def _recertify(source, candidate, tmp_path, monkeypatch, name, **claim):
    """Certify an already-certified bundle again, as a re-release would."""
    _, parent, root = candidate
    output = tmp_path / name / source.name
    enrichment.certify_source_enrichment(
        source,
        output,
        parent_h5=parent,
        artifact_root=root,
        compatibility_wheels=(tmp_path / "country.whl",),
        **claim,
    )
    return output


def test_recertifying_without_the_flag_warns_that_it_narrows_the_claim(
    candidate, tmp_path, monkeypatch
):
    """A declared range must not vanish into an exact pin without a word."""
    declared, _ = _qualify_candidate(candidate, tmp_path, monkeypatch, **_declare())
    with pytest.warns(RuntimeWarning, match="narrows the policyengine-us") as caught:
        narrowed = _recertify(declared, candidate, tmp_path, monkeypatch, "recertified")
    assert REMEDIATION in _narrowing_warning(caught, "policyengine-us")
    manifest, report = _certified(narrowed)
    assert manifest["compatible_model_packages"] == [
        {"name": "policyengine-us", "specifier": "==1.999.0"}
    ]
    # Recorded in the bundle too, so the narrowing survives the terminal that
    # printed the warning.
    assert report["compatibility"]["narrowed_claims"] == {
        "model": {
            "previous_specifiers": [">=1.999.0,<2"],
            "emitted_specifier": "==1.999.0",
            "first_version_no_longer_covered": "1.999.1",
        }
    }


REMEDIATION = "Pass --compatible-model-specifier"


def _narrowing_warning(caught, package):
    """The one narrowing warning ``caught`` holds for ``package``."""
    messages = [
        str(entry.message)
        for entry in caught
        if f"the {package} compatibility" in str(entry.message)
    ]
    assert len(messages) == 1, messages
    return messages[0]


def test_the_flags_remediation_is_offered_only_when_the_flags_were_missing(
    candidate, tmp_path, monkeypatch
):
    """Advice to pass the flags is noise to the run that just passed them.

    Re-certifying with a tighter range — dropping a patch release found bad
    after the fact — is a legitimate narrowing, and the warning naming what it
    gives up is the point. The remediation belongs to the run that forgot the
    options, not the one that used them.
    """
    wider, _ = _qualify_candidate(
        candidate,
        tmp_path,
        monkeypatch,
        **_declare(compatible_model_specifier="policyengine-us>=1.998.0,<2"),
    )
    with pytest.warns(RuntimeWarning) as forgot:
        _recertify(wider, candidate, tmp_path, monkeypatch, "reverted")
    assert REMEDIATION in _narrowing_warning(forgot, "policyengine-us")

    with pytest.warns(RuntimeWarning) as retightened:
        _recertify(wider, candidate, tmp_path, monkeypatch, "tightened", **_declare())
    message = _narrowing_warning(retightened, "policyengine-us")
    assert "1.998.0" in message
    assert REMEDIATION not in message


def test_recertifying_with_the_same_range_narrows_nothing(
    candidate, tmp_path, monkeypatch
):
    declared, _ = _qualify_candidate(candidate, tmp_path, monkeypatch, **_declare())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        again = _recertify(
            declared, candidate, tmp_path, monkeypatch, "recertified", **_declare()
        )
    assert not [entry for entry in caught if "narrows" in str(entry.message)]
    manifest, report = _certified(again)
    assert manifest["compatible_model_packages"] == [DECLARED_ENTRY]
    assert "narrowed_claims" not in report["compatibility"]


LOST_CORE = {
    "previous_specifiers": ["==3.99.0"],
    "emitted_specifier": "==3.100.0",
    "first_version_no_longer_covered": "3.99.0",
}


def test_a_moved_core_pin_is_reported_as_a_pin_not_a_claim():
    """Core has no claim to narrow: `CLAIM_FIELD` is `model` and only `model`.

    The loop that names lost coverage runs over Core too, and it should — if a
    bundle's Core pin ever moved it would drop every consumer on the old one.
    But Core's entry is always the exact tested pin, so calling that a narrowed
    "claim" would name a thing no producer can declare.
    """
    core = enrichment._narrowing_notice(
        "core", "policyengine-core", LOST_CORE, offer_flags=False
    )
    assert core == (
        "certification moves the policyengine-core compatibility pin this "
        "bundle already carried: ==3.99.0 covered 3.99.0 and the ==3.100.0 "
        "this run emits does not."
    )
    assert "claim" not in core
    model = enrichment._narrowing_notice(
        enrichment.CLAIM_FIELD,
        "policyengine-us",
        {
            "previous_specifiers": [">=1.999.0,<2"],
            "emitted_specifier": "==1.999.0",
            "first_version_no_longer_covered": "1.999.1",
        },
        offer_flags=True,
    )
    assert model.startswith("certification narrows the policyengine-us ")
    assert model.endswith(
        REMEDIATION
        + " with --compatibility-claim-declared-by to keep a declared range."
    )


def test_a_moved_core_runtime_is_refused_before_certification_narrows_anything(
    candidate, tmp_path, monkeypatch
):
    """Why the Core branch above has no end-to-end test: it cannot be reached.

    Re-certification validates the input bundle first, and that gate re-runs
    the loader qualification and requires the recorded receipt to equal the
    current runtime. A Core version that moved fails there, before the emitted
    pin could differ from the one the bundle carries. The Core branch stays in
    the loop as defence in depth — a silent revert is what the warning exists
    to prevent — but this is the wall it sits behind.
    """
    _, parent, root = candidate
    output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch)
    monkeypatch.setattr(
        enrichment,
        "run_native_loader_compatibility",
        lambda *args, **kwargs: {
            "status": "passed",
            "dataset_sha256": enrichment.sha256_file(root / "populace_us_2024.h5"),
            "packages": {
                "policyengine-us": {"version": "1.999.0"},
                "policyengine-core": {"version": "3.100.0"},
                "policyengine": {"version": "5.99.0"},
                "spm-calculator": {"version": "1.0.0"},
            },
        },
    )
    with pytest.raises(ReleaseContractError, match="receipt differs from actual"):
        _recertify(output, candidate, tmp_path, monkeypatch, "newer-core")


def test_first_certification_narrows_nothing(candidate, tmp_path, monkeypatch):
    """A pending candidate declares no compatibility, so there is none to lose."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch)
    assert not [entry for entry in caught if "narrows" in str(entry.message)]
    _, report = _certified(output)
    assert "narrowed_claims" not in report["compatibility"]


NARROWED_RECORD = {
    "model": {
        "previous_specifiers": [">=1.999.0,<2"],
        "emitted_specifier": "==1.999.0",
        "first_version_no_longer_covered": "1.999.1",
    }
}


def _narrowed_bundle(candidate, tmp_path, monkeypatch):
    """A certified bundle whose report records a narrowing, and a clean one."""
    declared, _ = _qualify_candidate(candidate, tmp_path, monkeypatch, **_declare())
    with pytest.warns(RuntimeWarning, match="narrows the policyengine-us"):
        narrowed = _recertify(declared, candidate, tmp_path, monkeypatch, "recertified")
    return narrowed, declared


def test_validation_output_surfaces_a_recorded_narrowing(
    candidate, tmp_path, monkeypatch, capsys
):
    """The record has to reach someone after the terminal that printed it.

    `certify_source_enrichment` warns on stderr, where CI noise or
    `PYTHONWARNINGS=ignore` buries it, and records `narrowed_claims` in the
    bundle. Validation is the next gate a later operator runs, so it reads the
    record back instead of reporting only `passed`.
    """
    _, parent, root = candidate
    narrowed, declared = _narrowed_bundle(candidate, tmp_path, monkeypatch)

    def _validate(bundle):
        assert (
            enrichment.main(
                [
                    "--release-dir",
                    str(bundle),
                    "--parent-h5",
                    str(parent),
                    "--artifact-root",
                    str(root),
                ]
            )
            == 0
        )
        return json.loads(capsys.readouterr().out)

    assert _validate(narrowed) == {
        "valid": True,
        "compatibility": "passed",
        "narrowed_claims": NARROWED_RECORD,
    }
    # A bundle that gave nothing up says nothing, so the key's presence is the
    # signal rather than an empty object every run has to read past. The
    # declared bundle still says what its range was measured against.
    assert _validate(declared) == {
        "valid": True,
        "compatibility": "passed",
        "claim_measurement": MEASURED_RECORD,
    }


@pytest.mark.parametrize(
    "claim",
    [
        {"compatible_model_specifier": "policyengine-uk>=1.999.0,<2"},
        {"compatibility_claim_declared_by": "  "},
        # A bare package name carries no specifier at all, which is checkable
        # without the tested version and so must be refused at the door.
        {"compatible_model_specifier": "policyengine-us"},
    ],
)
def test_an_unsound_claim_costs_no_qualification_run(
    candidate, tmp_path, monkeypatch, claim
):
    """The checks that need no tested version run before the long probe."""
    from importlib import metadata

    release, parent, root = candidate
    monkeypatch.setattr(
        enrichment,
        "run_native_loader_compatibility",
        lambda *args, **kwargs: pytest.fail("an unsound claim ran qualification"),
    )
    monkeypatch.setattr(
        enrichment,
        "validate_source_enrichment_candidate",
        lambda *args, **kwargs: pytest.fail(
            "an unsound claim ran candidate validation"
        ),
    )
    monkeypatch.setattr(metadata, "version", lambda name: "0.1.0")
    output = tmp_path / "certified" / release.name
    with pytest.raises(ValueError):
        enrichment.certify_source_enrichment(
            release,
            output,
            parent_h5=parent,
            artifact_root=root,
            compatibility_wheels=(tmp_path / "country.whl",),
            **_declare(**claim),
        )
    assert not output.exists()


@pytest.mark.parametrize(
    "forged",
    [
        {**DECLARED_ENTRY, "note": "approved verbally"},
        {**DECLARED_ENTRY, "name": "policyengine_us"},
        {k: v for k, v in DECLARED_ENTRY.items() if k != "basis"},
    ],
)
def test_declared_claim_carries_only_the_validated_fields(
    candidate, tmp_path, monkeypatch, forged
):
    """A report entry the validator cannot rebuild exactly is refused."""
    output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch, **_declare())
    _, parent, root = candidate
    report_path = output / enrichment.SOURCE_ENRICHMENT_FILE
    report = json.loads(report_path.read_text())
    report["compatibility"]["publisher_claims"]["model"] = forged
    _write(report_path, report)
    # The manifest keeps the canonical entry, so only the report-shape guard
    # can refuse this: the manifest-vs-report comparison is satisfied.
    _refresh(output, enrichment.SOURCE_ENRICHMENT_FILE)
    assert json.loads((output / "release_manifest.json").read_text())[
        "compatible_model_packages"
    ] == [DECLARED_ENTRY]
    with pytest.raises(ReleaseContractError, match="must record only"):
        enrichment.validate_source_enrichment_candidate(
            output,
            parent_h5=parent,
            artifact_root=root,
            require_compatibility=True,
            compatibility_wheels=(tmp_path / "country.whl",),
        )


def test_producer_validation_is_not_the_tamper_control(
    candidate, tmp_path, monkeypatch
):
    """A coordinated report+manifest edit validates, and that is not the guard.

    The report's only integrity anchor is its ``artifacts`` entry in the very
    manifest it authenticates, so an editor who rewrites both and restamps the
    hash produces a bundle this validator accepts — exactly as, before publisher
    claims existed, one who rewrote the exact pin did. What stands between an
    edited bundle and the Hub is :func:`_check_producer_source_identity`, the
    publish preflight, and the human publication decision. Pinned here so a
    later reader does not mistake the cross-check for a seal. The claim
    measurement (microcosm#1034) is no seal either: it is derived from the
    claim and the tested version, so the forger writes it too.
    """
    output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch)
    _, parent, root = candidate
    widened = {
        "name": "policyengine-us",
        "specifier": ">=1.999.0,<2",
        "basis": enrichment.PUBLISHER_CLAIM_BASIS,
        "declared_by": "nobody who ran certification",
    }
    report_path = output / enrichment.SOURCE_ENRICHMENT_FILE
    report = json.loads(report_path.read_text())
    report["compatibility"]["publisher_claims"] = {"model": widened}
    report["compatibility"]["claim_measurement"] = MEASURED_RECORD
    _write(report_path, report)
    manifest_path = output / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["compatible_model_packages"] = [widened]
    _write(manifest_path, manifest)
    _refresh(output, enrichment.SOURCE_ENRICHMENT_FILE)
    enrichment.validate_source_enrichment_candidate(
        output,
        parent_h5=parent,
        artifact_root=root,
        require_compatibility=True,
        compatibility_wheels=(tmp_path / "country.whl",),
    )


# ---------------------------------------------------------------------------
# What a declared range was measured against (microcosm#1034)
#
# The native-loader probe, and the stored-input contract it runs, grade only
# the tested policyengine-us version. A claim admits others, later and
# possibly earlier, that no check measured; the certified report says so.
# ---------------------------------------------------------------------------


def _validate_certified(output, candidate, tmp_path):
    _, parent, root = candidate
    return enrichment.validate_source_enrichment_candidate(
        output,
        parent_h5=parent,
        artifact_root=root,
        require_compatibility=True,
        compatibility_wheels=(tmp_path / "country.whl",),
    )


def _rewrite_report(output, mutate):
    path = output / enrichment.SOURCE_ENRICHMENT_FILE
    report = json.loads(path.read_text())
    mutate(report["compatibility"])
    _write(path, report)
    _refresh(output, enrichment.SOURCE_ENRICHMENT_FILE)


def test_a_declared_range_records_the_one_version_it_was_measured_against(
    candidate, tmp_path, monkeypatch
):
    output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch, **_declare())
    _, report = _certified(output)

    assert report["compatibility"]["claim_measurement"] == MEASURED_RECORD
    assert enrichment.recorded_claim_measurement(output) == MEASURED_RECORD
    _validate_certified(output, candidate, tmp_path)


def test_an_undeclared_certification_records_no_measurement(
    candidate, tmp_path, monkeypatch
):
    """The exact pin is measured by construction, and an undeclared bundle
    keeps the bytes it has always had."""
    output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch)
    _, report = _certified(output)

    assert "claim_measurement" not in report["compatibility"]
    assert enrichment.recorded_claim_measurement(output) == {}


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: c.pop("claim_measurement"), "claim_measurement is missing"),
        (
            lambda c: c["claim_measurement"]["model"].update(specifier=">=1.999.0,<3"),
            "specifier must be the declared claim's specifier",
        ),
        (
            lambda c: c["claim_measurement"]["model"].update(
                measured_versions=["1.999.0", "1.999.1"]
            ),
            "measured_versions must be exactly",
        ),
        (
            lambda c: c["claim_measurement"]["model"].update(measured_versions=[]),
            "measured_versions must be exactly",
        ),
        (
            lambda c: c["claim_measurement"]["model"].update(
                measured_versions=["1.999.1"]
            ),
            "measured_versions must be exactly",
        ),
        (
            lambda c: c["claim_measurement"]["model"].update(
                measured_versions="1.999.0"
            ),
            "measured_versions must be exactly",
        ),
        (
            lambda c: c["claim_measurement"]["model"].update(graded_by="hand"),
            "must record exactly 'measured_versions' and 'specifier'",
        ),
        (
            lambda c: c["claim_measurement"].update(core=MEASURED_RECORD["model"]),
            "must map 'model', and nothing else",
        ),
        (
            lambda c: c.update(claim_measurement="1.999.0"),
            "must map 'model', and nothing else",
        ),
    ],
    ids=[
        "missing",
        "other-specifier",
        "extra-version",
        "no-version",
        "other-version",
        "version-not-a-list",
        "extra-field",
        "core-field",
        "not-a-mapping",
    ],
)
def test_the_recorded_measurement_is_replayed_not_trusted(
    candidate, tmp_path, monkeypatch, mutate, message
):
    """A report edited after certification to claim more was measured, or to
    drop the record, is refused by name when the contract replays it."""
    output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch, **_declare())
    _rewrite_report(output, mutate)

    with pytest.raises(ReleaseContractError, match=message):
        _validate_certified(output, candidate, tmp_path)


def test_a_measurement_without_a_claim_is_refused(candidate, tmp_path, monkeypatch):
    output, _ = _qualify_candidate(candidate, tmp_path, monkeypatch)
    _rewrite_report(output, lambda c: c.update(claim_measurement=MEASURED_RECORD))

    with pytest.raises(
        ReleaseContractError, match="declares no publisher compatibility claim"
    ):
        _validate_certified(output, candidate, tmp_path)


def test_a_pending_candidate_cannot_record_a_measurement(candidate):
    release, _, _ = candidate
    path = release / enrichment.SOURCE_ENRICHMENT_FILE
    report = json.loads(path.read_text())
    report["compatibility"]["claim_measurement"] = MEASURED_RECORD
    _write(path, report)
    _refresh(release, enrichment.SOURCE_ENRICHMENT_FILE)

    with pytest.raises(
        ReleaseContractError,
        match="pending source enrichment must not record a claim_measurement",
    ):
        _validate(candidate)


def test_only_the_model_claim_has_a_measured_version():
    with pytest.raises(ValueError, match="only the 'model' claim"):
        enrichment.claim_measurement_record(
            {"core": {"specifier": "==3.99.0"}}, measured_version="3.99.0"
        )


def _hypothesis():
    pytest.importorskip("hypothesis")
    import hypothesis
    from hypothesis import strategies as st

    return hypothesis, st


def _accepted_claims(st):
    """(tested version, claim entry) pairs compatibility_claim_entry accepts,
    over releases, pre-releases and several claim shapes."""
    versions = st.builds(
        lambda major, minor, micro, pre: f"{major}.{minor}.{micro}{pre}",
        st.integers(0, 3),
        st.integers(0, 12),
        st.integers(0, 9),
        st.sampled_from(["", "", "", "rc1"]),
    )

    @st.composite
    def pair(draw):
        from packaging.version import Version

        tested = draw(versions, label="tested")
        v = Version(tested)
        shape = draw(
            st.sampled_from(
                [
                    f">={v.public},<{v.major}.{v.minor + 1}",
                    f">={v.public},<{v.major + 1}",
                    f"~={v.major}.{v.minor}.{v.micro}",
                    f"=={v.public}",
                    f">={v.major}.0.0,<{v.major}.{v.minor + 2}",
                    f">={v.public},<{v.major + 1},!={v.major}.{v.minor}.{v.micro + 1}",
                ]
            ),
            label="specifier",
        )
        try:
            entry = enrichment.compatibility_claim_entry(
                shape, package="policyengine-us", version=tested, declared_by="owner"
            )
        except ValueError:
            entry = None
        return tested, entry

    return pair()


def test_property_a_measurement_names_the_tested_version_and_the_claim_verbatim():
    """For all tested versions and all claims compatibility_claim_entry
    accepts over them, the record names exactly the claim's specifier,
    character for character, and exactly one measured version, the tested
    one; it is deterministic, and the replay check accepts it."""
    hypothesis, st = _hypothesis()

    @hypothesis.settings(max_examples=300, deadline=None)
    @hypothesis.given(pair=_accepted_claims(st))
    def check(pair):
        tested, entry = pair
        hypothesis.assume(entry is not None)
        claims = {"model": entry}

        record = enrichment.claim_measurement_record(claims, measured_version=tested)

        assert record == {
            "model": {"specifier": entry["specifier"], "measured_versions": [tested]}
        }
        assert record == enrichment.claim_measurement_record(
            json.loads(json.dumps(claims)), measured_version=tested
        )
        assert (
            enrichment._claim_measurement_failures(
                {"claim_measurement": record},
                claims,
                declared=True,
                measured_version=tested,
            )
            == []
        )

    check()


def test_property_the_replay_accepts_a_measurement_iff_it_is_the_derived_one():
    """For all recorded measurements, near the valid one or not, the replay
    check accepts the record if and only if it equals the record derived
    from the declared claim and the replayed version (an independent
    comparison), and refuses a record with no claim to describe."""
    hypothesis, st = _hypothesis()
    tested = "1.999.0"
    entry = DECLARED_ENTRY
    valid = {"model": {"specifier": entry["specifier"], "measured_versions": [tested]}}
    scalars = st.one_of(
        st.sampled_from([entry["specifier"], ">=1.999.0,<3", "", tested, "2.0.0"]),
        st.none(),
        st.integers(-1, 2),
    )
    versions = st.one_of(
        st.lists(st.sampled_from([tested, "2.0.0", "1.998.0"]), max_size=3),
        scalars,
    )
    inner = st.one_of(
        st.fixed_dictionaries({"specifier": scalars, "measured_versions": versions}),
        st.dictionaries(
            st.sampled_from(["specifier", "measured_versions", "x"]), scalars
        ),
        scalars,
    )
    records = st.one_of(
        st.just(valid),
        st.dictionaries(st.sampled_from(["model", "core"]), inner, max_size=2),
        scalars,
    )

    @hypothesis.settings(max_examples=300, deadline=None)
    @hypothesis.given(record=records, present=st.booleans(), declared=st.booleans())
    def check(record, present, declared):
        compatibility = {"claim_measurement": record} if present else {}

        failures = enrichment._claim_measurement_failures(
            compatibility,
            {"model": entry} if declared else {},
            declared=declared,
            measured_version=tested,
        )

        if declared:
            assert (failures == []) == (present and record == valid)
        else:
            assert (failures == []) == (not present)
        assert all("claim_measurement" in failure for failure in failures)

    check()


def test_the_producer_inventories_cover_the_build_folder_rewrite() -> None:
    """Both enrichment builders rewrite their manifests for their release with
    microcosm.data.build_folder_manifests, so producer authentication hashes
    that module too."""
    helper = "packages/microcosm-data/src/microcosm/data/build_folder_manifests.py"

    assert helper in enrichment.PRODUCER_SOURCE_FILES
    assert helper in enrichment.RECEIPT_RELEASE_PRODUCER_FILES


# --------------------------------------------------------------------------
# The build's check results and verification report (tracker task 3.1 · 10)
# --------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _ship_check_results_and_report(
    release, *, check_parts=None, edit_report=None
) -> None:
    """Write the build's ``check_results.json`` and ``verification_report.json``
    as ``microcosm-verify-release-build`` writes them for a source enrichment
    (one ``source_enrichment`` part, its promotion group skipped), list both
    in the release manifest and record the part in ``code.check_parts``."""

    policy = _sha256_bytes(b"source_enrichment policy")
    check_results = {
        "schema_version": 1,
        "kind": "microcosm_check_results",
        "country": "us",
        "parts": [
            {
                "part": "source_enrichment",
                "checks_file": {
                    "path": "packages/microcosm-build/src/microcosm/build/us/checks.json",
                    "sha256": _sha256_bytes(b"us/checks.json"),
                    "version": 1,
                },
                "run": {
                    "release_candidate": True,
                    "reduced_build": None,
                    "synthetic_smoke": False,
                    "mode": "enforce",
                    "conditions": {
                        "receipt_operation": False,
                        "spm_role_operation": True,
                    },
                    "waivers": {},
                    "policy_sha256": policy,
                },
                "finished": True,
                "stopped_at": None,
                "stages": [
                    {
                        "stage": "source_enrichment.candidate",
                        "status": "passed",
                        "decided_at": None,
                        "outcomes": [
                            {
                                "entry": "us_source_enrichment_release_layout",
                                "check": "us_source_enrichment_release_layout",
                                "criticality": "release_blocking",
                                "status": "passed",
                                "blocking": False,
                                "waived": False,
                                "reduced_build_record": None,
                                "reason": None,
                                "failures": [],
                                "details": {},
                                "evidence_sha256": None,
                            }
                        ],
                    }
                ],
            }
        ],
    }
    build_path = release / "build_manifest.json"
    build = json.loads(build_path.read_text())
    commit = "a" * 40
    build["code"] = {
        **build.get("code", {}),
        "git_commit": commit,
        "check_parts": (
            {"source_enrichment": policy} if check_parts is None else check_parts
        ),
    }
    _write(build_path, build)
    results_bytes = json.dumps(check_results, indent=1).encode()
    (release / "check_results.json").write_bytes(results_bytes)
    manifest_path = release / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    report = {
        "schema_version": 1,
        "kind": "microcosm_verification_report",
        "country": "us",
        "release": release.name,
        "build": manifest["build"],
        "build_commit": commit,
        "verification_commit": "b" * 40,
        "verified_at": "2026-12-30T12:00:00Z",
        "verdict": "failed",
        "release_candidate": True,
        "reduced_parts": {},
        "groups": {
            "build": {
                "mode": "enforce",
                "verdict": "passed",
                "entries": 1,
                "blocking": [],
                "waived": [],
            },
            "promotion": {
                "mode": "skip",
                "verdict": "failed",
                "entries": 0,
                "blocking": [],
                "waived": [],
            },
        },
        "check_results": {
            "path": "check_results.json",
            "sha256": _sha256_bytes(results_bytes),
        },
        "data_files": [
            {"path": entry["path"], "sha256": entry["sha256"]}
            for entry in manifest["artifacts"].values()
            if entry.get("kind") == "microdata"
            or entry.get("path") == "calibration_diagnostics.json"
        ],
    }
    if edit_report is not None:
        edit_report(report)
    _write(release / "verification_report.json", report)
    for key in ("check_results", "verification_report"):
        manifest["artifacts"][key] = {
            "kind": "diagnostics",
            "path": f"{key}.json",
            "repo_id": enrichment.REPO_ID,
            "role": key,
            "sha256": enrichment.sha256_file(release / f"{key}.json"),
        }
    _write(manifest_path, manifest)


def _fail_the_build_group(report) -> None:
    report["groups"]["build"].update(verdict="failed", blocking=["an_entry"])


@pytest.mark.parametrize(
    ("ship", "refusal"),
    [
        ({}, None),
        (
            {"edit_report": _fail_the_build_group},
            "groups.build.verdict is 'failed'",
        ),
        (
            {"check_parts": {"national": "c" * 64}},
            r"code.check_parts must name exactly the parts \['source_enrichment'\]",
        ),
    ],
)
def test_the_contract_checks_an_enrichments_report(
    build_folder_candidate, tmp_path, monkeypatch, ship, refusal
):
    """A certified enrichment that ships its check results and verification
    report is checked against them, as other builds are: its one part is
    ``source_enrichment``, and its build group passed."""

    _, parent, root = build_folder_candidate
    release, _ = _qualify_candidate(build_folder_candidate, tmp_path, monkeypatch)
    _ship_check_results_and_report(release, **ship)

    def validate():
        return validate_release_dir(
            release,
            parent_h5=parent,
            artifact_root=root,
            compatibility_wheels=(tmp_path / "country.whl",),
        )

    if refusal is None:
        assert validate() == []
    else:
        with pytest.raises(ReleaseContractError, match=refusal):
            validate()
