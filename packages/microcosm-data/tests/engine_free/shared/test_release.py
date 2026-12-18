"""Tests split from packages/microcosm-data/tests/test_release.py."""

# ruff: noqa: F403, F405

# The annual build-folder fixtures, which build on this module's release_dir.
from test_support.microcosm_data.annual_projections import (  # noqa: F401
    US_ANNUAL_RELEASE,
    annual_build_folder,
    national_build,
)
from test_support.microcosm_data.release import *


def test_prepare_build_folder_release_lists_each_file_with_its_role(
    release_dir: Path, artifact_root: Path, monkeypatch
) -> None:
    national = _as_uk_national_build_folder_release(release_dir)
    monkeypatch.setattr(
        release_module, "validate_release_dir", lambda _path, **_kwargs: []
    )

    prepared = release_module.prepare_build_folder_release(
        national, artifact_root=artifact_root
    )

    assert prepared.repository == "policyengine/populace-uk-private"
    assert (prepared.release, prepared.build) == (
        UK_NATIONAL_RELEASE_ID,
        UK_NATIONAL_BUILD,
    )
    assert prepared.release_role == "national"
    files = {item.name: item for item in prepared.files}
    assert {name: item.role for name, item in files.items()} == {
        "release_manifest.json": "release_manifest",
        "build_manifest.json": "build_manifest",
        "populace_us_2024.h5": "dataset",
        "populace_us_2024_calibration.npz": "calibration_weights",
        "calibration_diagnostics.json": "calibration_diagnostics",
        "us_source_coverage.json": "us_source_coverage",
        "release_certification.json": "release_certification",
        **{name: key for key, name in GATE_EVIDENCE_FILES.items()},
        US_STORED_INPUTS_EVIDENCE_FILE: US_STORED_INPUTS_EVIDENCE_KEY,
    }
    assert files["populace_us_2024.h5"].path == artifact_root / "populace_us_2024.h5"
    assert files["build_manifest.json"].path == national / "build_manifest.json"
    for item in prepared.files:
        assert item.sha256 == _sha256(item.path)
        assert item.bytes == item.path.stat().st_size


def test_prepare_build_folder_release_publishes_the_checksum_ledger(
    tmp_path: Path, monkeypatch
) -> None:
    from test_support.microcosm_data.build_folders import register_uk_local_release

    from .test_local_area_contract import _write_local_bundle

    register_uk_local_release(monkeypatch, UK_LOCAL_RELEASE_ID)
    release_dir = _write_local_bundle(tmp_path, release_id=UK_LOCAL_RELEASE_ID)

    prepared = release_module.prepare_build_folder_release(
        release_dir, artifact_root=tmp_path
    )

    roles = {item.name: item.role for item in prepared.files}
    assert roles["sha256sums.txt"] == "checksums"
    assert roles["populace_us_2024_acs_local.h5"] == "dataset"
    assert prepared.release_role == "local_area"


def test_build_folder_identity_says_where_a_tagged_release_publishes(
    release_dir: Path,
) -> None:
    """A directory named after a US build ID is no release: US builds
    publish into the US releases, and the other UK releases take no new
    builds, once their repositories record their builds in releases.json."""
    with pytest.raises(
        ValueError, match="does not publish into build folders"
    ) as refusal:
        release_module.build_folder_identity(release_dir)

    assert "microcosm-us-2024-national" in str(refusal.value)
    assert "tools/publish_release.sh" not in str(refusal.value)
    assert "take no new builds" in str(refusal.value)


def test_no_build_folder_publication_takes_an_unregistered_uk_local_area_release(
    artifact_root: Path, tmp_path: Path
) -> None:
    """Build-folder publication takes no complete bundle of a UK local-area
    release that the registry does not name, and each refusal points to the
    registry (microcosm#1586)."""
    from .test_local_area_contract import _write_local_bundle

    unregistered = _write_local_bundle(tmp_path, release_id=UK_LOCAL_RELEASE_ID)
    refusals = []

    with pytest.raises(
        ValueError, match="does not publish into build folders"
    ) as refusal:
        release_module.build_folder_identity(unregistered)
    refusals.append(refusal)
    with pytest.raises(
        ValueError, match="does not publish into build folders"
    ) as refusal:
        release_module.prepare_build_folder_release(
            unregistered, artifact_root=artifact_root
        )
    refusals.append(refusal)

    for refusal in refusals:
        assert release_module.UNREGISTERED_UK_LOCAL_RELEASE_ADVICE in str(refusal.value)
        assert "take no new builds" not in str(refusal.value)


def test_prepare_build_folder_release_refuses_a_tagged_release(
    release_dir: Path, artifact_root: Path
) -> None:
    with pytest.raises(ValueError, match="does not publish into build folders"):
        release_module.prepare_build_folder_release(
            release_dir, artifact_root=artifact_root
        )


def test_prepare_build_folder_release_refuses_changed_or_missing_files(
    release_dir: Path, artifact_root: Path, monkeypatch
) -> None:
    national = _as_uk_national_build_folder_release(release_dir)
    monkeypatch.setattr(
        release_module, "validate_release_dir", lambda _path, **_kwargs: []
    )
    (artifact_root / "populace_us_2024.h5").write_bytes(b"other bytes")
    with pytest.raises(ValueError, match="populace_us_2024.h5 has sha256"):
        release_module.prepare_build_folder_release(
            national, artifact_root=artifact_root
        )
    (artifact_root / "populace_us_2024.h5").unlink()
    with pytest.raises(FileNotFoundError, match="populace_us_2024.h5"):
        release_module.prepare_build_folder_release(
            national, artifact_root=artifact_root
        )


def test_prepare_build_folder_release_publishes_to_one_repository(
    release_dir: Path, artifact_root: Path, monkeypatch
) -> None:
    national = _as_uk_national_build_folder_release(release_dir)
    monkeypatch.setattr(
        release_module, "validate_release_dir", lambda _path, **_kwargs: []
    )
    with pytest.raises(ValueError, match="names policyengine/populace-uk-private"):
        release_module.prepare_build_folder_release(
            national, artifact_root=artifact_root, repository="policyengine/other"
        )
    manifest_path = national / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifacts"]["calibration_diagnostics"]["repo_id"] = "policyengine/other"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="more than one repository"):
        release_module.prepare_build_folder_release(
            national, artifact_root=artifact_root
        )


@pytest.mark.parametrize("status_code", [None, 403, 503])
def test_a_hub_that_could_not_be_asked_is_not_an_absent_file(
    status_code: int | None,
) -> None:
    """LocalEntryNotFoundError is also an EntryNotFoundError and a
    FileNotFoundError, but says nothing about the file; only the Hub's answer
    that it is absent counts (review of #1571)."""
    from test_support.microcosm_data import hub_errors

    assert not release_module._is_absent_entry_error(
        hub_errors.hub_unreachable("r", "f", status_code=status_code)
    )
    assert release_module._is_absent_entry_error(
        hub_errors.missing_on_hub("r", "f", "main")
    )


#: Synthetic contract warnings, worded as the dense line's disclosure walk
#: worded them until María's ruling of 2026-10-26 dropped it: a file and the
#: paths in it, never a value (microcosm#1301).
_CONTRACT_WARNINGS = [
    "synthetic.json carries 1 per-area support figure(s) (rows, ESS or distinct "
    "sources), which a dense release should withhold (microcosm#1301); first "
    "at ['areas[0].rows'].",
    "other.json cannot be read and walked as JSON, so the disclosure walk "
    "cannot rule out a per-area support figure in it (microcosm#1301).",
]


def _microcosm_named_artifacts(artifact_root: Path) -> Path:
    """The artifact root with the dataset and weights under the names new US
    builds declare."""
    for name in ("populace_us_2024.h5", "populace_us_2024_calibration.npz"):
        (artifact_root / name).rename(
            artifact_root / name.replace("populace_", "microcosm_")
        )
    return artifact_root


def test_prepare_build_folder_release_lists_a_us_national_build(
    release_dir: Path, artifact_root: Path, monkeypatch
) -> None:
    national = _as_us_national_build_folder_release(release_dir)
    root = _microcosm_named_artifacts(artifact_root)
    monkeypatch.setattr(
        release_module, "validate_release_dir", lambda _path, **_kwargs: []
    )

    prepared = release_module.prepare_build_folder_release(national, artifact_root=root)

    assert prepared.repository == "policyengine/populace-us"
    assert (prepared.release, prepared.build) == (US_NATIONAL_RELEASE_ID, RELEASE_ID)
    assert prepared.release_role == "national"
    roles = {item.name: item.role for item in prepared.files}
    assert roles["microcosm_us_2024.h5"] == "dataset"
    assert roles["microcosm_us_2024_calibration.npz"] == "calibration_weights"


def test_build_folder_files_lists_what_publication_publishes(
    release_dir: Path, artifact_root: Path, monkeypatch
) -> None:
    """A staged bundle lists a build folder with the publisher's own listing:
    the same files, roles, paths and digests, with no release contract run."""
    national = _as_us_national_build_folder_release(release_dir)
    root = _microcosm_named_artifacts(artifact_root)
    monkeypatch.setattr(
        release_module, "validate_release_dir", lambda _path, **_kwargs: []
    )
    prepared = release_module.prepare_build_folder_release(national, artifact_root=root)

    def refuse_contract(*_args, **_kwargs):
        raise AssertionError("build_folder_files ran a release contract")

    monkeypatch.setattr(release_module, "validate_release_dir", refuse_contract)
    monkeypatch.setattr(
        release_module, "validate_evidence_release_dir", refuse_contract
    )

    listed = release_module.build_folder_files(national, artifact_root=root)

    assert tuple(listed) == prepared.files
    assert {item.name: item.role for item in listed}["microcosm_us_2024.h5"] == (
        "dataset"
    )
    assert next(
        item for item in listed if item.name == "microcosm_us_2024.h5"
    ).path == (root / "microcosm_us_2024.h5")


def test_build_folder_files_refuses_an_artifact_whose_bytes_changed(
    release_dir: Path, artifact_root: Path
) -> None:
    national = _as_us_national_build_folder_release(release_dir)
    root = _microcosm_named_artifacts(artifact_root)
    (root / "microcosm_us_2024.h5").write_bytes(b"other bytes")

    with pytest.raises(ValueError, match="release_manifest.json records"):
        release_module.build_folder_files(national, artifact_root=root)


def test_build_folder_files_refuses_a_missing_artifact(release_dir: Path) -> None:
    national = _as_us_national_build_folder_release(release_dir)

    with pytest.raises(FileNotFoundError, match="microcosm_us_2024.h5"):
        release_module.build_folder_files(national)


def test_prepare_build_folder_release_lists_the_bound_gate_evidence(
    release_dir: Path, artifact_root: Path, monkeypatch
) -> None:
    """Route A remediation PR-3: a build publishes the files its release
    manifest declares, so the gate verdicts ship because the manifest binds
    them, each from the build's own directory."""
    national = _as_us_national_build_folder_release(release_dir)
    root = _microcosm_named_artifacts(artifact_root)
    monkeypatch.setattr(
        release_module, "validate_release_dir", lambda _path, **_kwargs: []
    )

    prepared = release_module.prepare_build_folder_release(national, artifact_root=root)

    files = {item.name: item for item in prepared.files}
    for name in GATE_EVIDENCE_FILES.values():
        assert files[name].path == national / name


def test_prepare_build_folder_release_repeats_the_contract_warnings_and_proceeds(
    release_dir: Path, artifact_root: Path, monkeypatch
) -> None:
    """A release contract warning is repeated as a warning and listed with the
    build, never refused (microcosm#1301)."""
    national = _as_us_national_build_folder_release(release_dir)
    root = _microcosm_named_artifacts(artifact_root)
    monkeypatch.setattr(
        release_module,
        "validate_release_dir",
        lambda _path, **_kwargs: list(_CONTRACT_WARNINGS),
    )

    with pytest.warns(UserWarning, match="release contract: synthetic.json carries"):
        prepared = release_module.prepare_build_folder_release(
            national, artifact_root=root
        )

    assert prepared.contract_warnings == tuple(_CONTRACT_WARNINGS)


def test_prepare_build_folder_release_publishes_a_build_whose_diagnostics_failed(
    release_dir: Path, artifact_root: Path, monkeypatch
) -> None:
    """A build whose calibration diagnostics generation failed still publishes
    its dataset, with a warning, and lists no diagnostics file."""
    national = _as_us_national_build_folder_release(release_dir)
    root = _microcosm_named_artifacts(artifact_root)
    (national / "calibration_diagnostics.json").unlink()
    manifest_path = national / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifacts"].pop("calibration_diagnostics")
    manifest["calibration_diagnostics"] = {
        "status": "failed",
        "expected_schema_version": 8,
        "error_code": "validation_error",
        "message": "Target hierarchy is incomplete.",
    }
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setattr(
        release_module, "validate_release_dir", lambda _path, **_kwargs: []
    )

    with pytest.warns(UserWarning, match="generation failed"):
        prepared = release_module.prepare_build_folder_release(
            national, artifact_root=root
        )

    names = {item.name for item in prepared.files}
    assert prepared.calibration_diagnostics_available is False
    assert "calibration_diagnostics.json" not in names
    assert "microcosm_us_2024.h5" in names


def test_prepare_build_folder_release_lists_an_annual_build(
    annual_build_folder: Path,  # noqa: F811
    artifact_root: Path,
) -> None:
    """An annual build passes its contract and publishes, as a build of the
    annual release whose role is national, the base national build's files,
    one H5 per projected year, the candidate manifest, its acceptance report
    and the per-year receipts."""
    prepared = release_module.prepare_build_folder_release(
        annual_build_folder, artifact_root=artifact_root
    )

    assert (prepared.release, prepared.build) == (
        US_ANNUAL_RELEASE,
        f"{RELEASE_ID}-annual-20261110T120000Z-a1b2c3d4",
    )
    assert prepared.release_role == "national"
    files = {item.name: item for item in prepared.files}
    assert files["microcosm_us_2024.h5"].role == "dataset"
    assert files["microcosm_us_2025.h5"].role == "dataset"
    assert files["microcosm_us_2025.h5"].path == artifact_root / "microcosm_us_2025.h5"
    assert {
        "annual_manifest.json",
        "annual_acceptance.json",
        "projection_2025.json",
        "microcosm_us_2024_calibration.npz",
        "calibration_diagnostics.json",
    } <= set(files)


def test_the_build_folder_refusal_advice_names_every_us_release() -> None:
    from microcosm.data.contract import US_RELEASES

    for release in US_RELEASES:
        assert release.removeprefix("microcosm-us-2024") in (
            release_module.TAGGED_RELEASE_ADVICE
        )


def test_prepare_build_folder_release_refuses_a_build_of_another_role(
    release_dir: Path, artifact_root: Path, monkeypatch
) -> None:
    """An ACS local-area build declares the local-area role; the national
    release, whose role is national, refuses it."""
    national = _as_us_national_build_folder_release(release_dir)
    manifest_path = national / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["dataset_role"] = "non_default_local_area"
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setattr(
        release_module, "validate_release_dir", lambda _path, **_kwargs: []
    )

    with pytest.raises(ValueError, match="role"):
        release_module.prepare_build_folder_release(
            national, artifact_root=_microcosm_named_artifacts(artifact_root)
        )


def test_prepare_build_folder_release_checks_an_evidence_build_with_its_contract(
    release_dir: Path, artifact_root: Path, monkeypatch
) -> None:
    """An evidence-tier build ships its failures on purpose, so the build-
    folder publisher checks it with the evidence contract, never the
    certified one."""
    national = _as_us_national_build_folder_release(release_dir)
    evidence = national.rename(national.with_name("microcosm-us-2024-evidence"))
    for name in ("release_manifest.json", "build_manifest.json"):
        manifest = json.loads((evidence / name).read_text())
        manifest["release"] = "microcosm-us-2024-evidence"
        (evidence / name).write_text(json.dumps(manifest))
    checked = []
    monkeypatch.setattr(
        release_module,
        "validate_release_dir",
        lambda _path, **_kwargs: pytest.fail("the certified contract ran"),
    )
    monkeypatch.setattr(
        release_module,
        "validate_evidence_release_dir",
        lambda path, **_options: checked.append(Path(path)),
    )

    prepared = release_module.prepare_build_folder_release(
        evidence, artifact_root=_microcosm_named_artifacts(artifact_root)
    )

    assert checked == [evidence]
    assert prepared.release == "microcosm-us-2024-evidence"
    assert prepared.release_role == "national"


def _with_release_type(release_dir: Path, release_type: str) -> Path:
    manifest_path = release_dir / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["release_type"] = release_type
    manifest_path.write_text(json.dumps(manifest))
    return release_dir


def test_prepare_build_folder_release_passes_parent_inputs_to_the_contract(
    release_dir: Path, artifact_root: Path, tmp_path: Path, monkeypatch
) -> None:
    """A source enrichment's contract replays its parent's H5 and the tested
    wheels, so the build-folder publisher passes them through."""
    national = _with_release_type(
        _as_us_national_build_folder_release(release_dir), "source_enrichment"
    )
    passed = {}

    def contract(_path, **kwargs):
        passed.update(kwargs)
        return []

    monkeypatch.setattr(release_module, "validate_release_dir", contract)
    parent_h5 = tmp_path / "parent.h5"
    wheel = tmp_path / "policyengine_us-2.2.1-py3-none-any.whl"

    release_module.prepare_build_folder_release(
        national,
        artifact_root=_microcosm_named_artifacts(artifact_root),
        parent_h5=parent_h5,
        compatibility_wheels=(wheel,),
    )

    assert passed["parent_h5"] == parent_h5
    assert passed["compatibility_wheels"] == (wheel,)


def test_prepare_build_folder_release_refuses_parent_inputs_for_a_plain_build(
    release_dir: Path, artifact_root: Path, tmp_path: Path
) -> None:
    national = _as_us_national_build_folder_release(release_dir)

    with pytest.raises(ValueError, match="source_enrichment"):
        release_module.prepare_build_folder_release(
            national,
            artifact_root=_microcosm_named_artifacts(artifact_root),
            parent_h5=tmp_path / "parent.h5",
        )


def _record_the_build_checks(release_dir: Path, *, record: object = None) -> None:
    """Write the record a build's own checks leave in its build manifest once
    they pass (or ``record`` in its place)."""
    manifest_path = release_dir / "build_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["build_checks"] = (
        record
        if record is not None
        else {
            "schema_version": 1,
            "build": manifest["build"],
            "command": "tools/certify_build.py",
            "overrides": [],
        }
    )
    manifest_path.write_text(json.dumps(manifest))


def test_prepare_build_folder_release_leaves_the_data_checks_to_a_build_that_ran_them(
    release_dir: Path, artifact_root: Path, monkeypatch
) -> None:
    """Upload repeats the release contract's data checks (the US critical
    targets, source coverage, stored inputs and local-area check results) only
    for a build made before the build ran them itself; a build whose manifest
    records its own checks gets the files, SHA-256 and manifest checks only."""
    national = _as_us_national_build_folder_release(release_dir)
    root = _microcosm_named_artifacts(artifact_root)
    data_checks_seen = []

    def contract(_path, **kwargs):
        data_checks_seen.append(kwargs.get("data_checks", True))
        return []

    monkeypatch.setattr(release_module, "validate_release_dir", contract)

    release_module.prepare_build_folder_release(national, artifact_root=root)
    _record_the_build_checks(national)
    release_module.prepare_build_folder_release(national, artifact_root=root)

    assert data_checks_seen == [True, False]


def test_prepare_build_folder_release_leaves_an_evidence_build_s_data_checks_to_it(
    release_dir: Path, artifact_root: Path, monkeypatch
) -> None:
    national = _as_us_national_build_folder_release(release_dir)
    evidence = national.rename(national.with_name("microcosm-us-2024-evidence"))
    for name in ("release_manifest.json", "build_manifest.json"):
        manifest = json.loads((evidence / name).read_text())
        manifest["release"] = "microcosm-us-2024-evidence"
        (evidence / name).write_text(json.dumps(manifest))
    _record_the_build_checks(evidence)
    data_checks_seen = []
    monkeypatch.setattr(
        release_module,
        "validate_evidence_release_dir",
        lambda _path, **kwargs: data_checks_seen.append(
            kwargs.get("data_checks", True)
        ),
    )

    release_module.prepare_build_folder_release(
        evidence, artifact_root=_microcosm_named_artifacts(artifact_root)
    )

    assert data_checks_seen == [False]


def test_prepare_build_folder_release_refuses_a_malformed_record_of_the_build_checks(
    release_dir: Path, artifact_root: Path, monkeypatch
) -> None:
    national = _as_us_national_build_folder_release(release_dir)
    _record_the_build_checks(national, record={"schema_version": 1})
    monkeypatch.setattr(
        release_module, "validate_release_dir", lambda _path, **_kwargs: []
    )

    with pytest.raises(ValueError, match="build_checks"):
        release_module.prepare_build_folder_release(
            national, artifact_root=_microcosm_named_artifacts(artifact_root)
        )


# --- Upload finishes the checks a US certification could not (7b · 6) ---
#
# US certification writes release_certification.json before its final build
# checks run. When they refuse a scored build, both manifests stay without
# the build checks' record, and upload runs those checks. It records them,
# with the overrides certification was given and its own, so the published
# build manifest lists every override the build was given.

PUBLICATION_COMMAND = "microcosm-publish-release-build"


@pytest.fixture
def build_check_contracts(monkeypatch) -> list[tuple[str, Path, dict]]:
    """Each release contract the build checks run, in place of the real ones."""
    from microcosm.data import contract as contract_module

    calls: list[tuple[str, Path, dict]] = []

    def certified_contract(path, **kwargs):
        calls.append(("certified", Path(path), kwargs))
        return []

    def evidence_contract(path, **kwargs):
        calls.append(("evidence", Path(path), kwargs))

    monkeypatch.setattr(contract_module, "validate_release_dir", certified_contract)
    monkeypatch.setattr(
        contract_module, "validate_evidence_release_dir", evidence_contract
    )
    return calls


def _a_certified_us_build_without_its_checks(
    release_dir: Path,
    *,
    certification_overrides: list[str] | None = None,
    reform_validation: dict | None = None,
    staging: dict | None = None,
) -> Path:
    """A US national build whose certification wrote its record and both
    manifests, and whose final build checks then refused it."""
    from test_support.microcosm_data.release_certification import (
        write_us_release_certification,
    )

    national = _as_us_national_build_folder_release(release_dir)
    write_us_release_certification(
        national,
        lambda record: record.update(overrides=list(certification_overrides or [])),
    )
    if reform_validation is not None:
        (national / "reform_validation.json").write_text(json.dumps(reform_validation))
    if staging is not None:
        manifest_path = national / "build_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["staging"] = staging
        manifest_path.write_text(json.dumps(manifest))
    return national


def test_upload_runs_and_records_the_checks_a_refused_certification_left(
    release_dir: Path, artifact_root: Path, build_check_contracts, monkeypatch
) -> None:
    national = _a_certified_us_build_without_its_checks(release_dir)
    root = _microcosm_named_artifacts(artifact_root)
    manifest_path = national / "build_manifest.json"
    before = manifest_path.read_bytes()

    # A US national calibration build needs its reform validation, complete
    # unless upload is told to go on.
    with pytest.raises(ReleaseContractError, match="reform_validation.json is missing"):
        release_module.complete_build_checks_at_upload(national, artifact_root=root)
    (national / "reform_validation.json").write_text(
        json.dumps({"out_of_sample_simulated": False})
    )
    with pytest.raises(ReleaseContractError, match="out_of_sample_simulated=false"):
        release_module.complete_build_checks_at_upload(national, artifact_root=root)
    assert manifest_path.read_bytes() == before
    assert build_check_contracts == []

    assert release_module.complete_build_checks_at_upload(
        national, artifact_root=root, allow_incomplete_reform_validation=True
    )

    assert build_check_contracts == [("certified", national, {"artifact_root": root})]
    assert json.loads(manifest_path.read_text())["build_checks"] == {
        "schema_version": 1,
        "build": RELEASE_ID,
        "command": PUBLICATION_COMMAND,
        "overrides": ["--allow-incomplete-reform-validation"],
    }
    # The build now carries the record, so the upload checks alone run when
    # its files are listed.
    data_checks_seen = []
    monkeypatch.setattr(
        release_module,
        "validate_release_dir",
        lambda _path, **kwargs: data_checks_seen.append(kwargs["data_checks"]) or [],
    )
    release_module.prepare_build_folder_release(national, artifact_root=root)
    assert data_checks_seen == [False]


def test_upload_records_the_overrides_certification_was_given_with_its_own(
    release_dir: Path, artifact_root: Path, build_check_contracts
) -> None:
    national = _a_certified_us_build_without_its_checks(
        release_dir,
        certification_overrides=["--allow-missing-staging"],
        reform_validation={"out_of_sample_simulated": True},
        staging={"enabled": True, "run_id": "r", "uploads_succeeded": 3},
    )

    assert release_module.complete_build_checks_at_upload(
        national, artifact_root=_microcosm_named_artifacts(artifact_root)
    )

    record = json.loads((national / "build_manifest.json").read_text())["build_checks"]
    assert record["command"] == PUBLICATION_COMMAND
    assert record["overrides"] == ["--allow-missing-staging"]


def test_upload_runs_an_evidence_build_s_checks_with_the_evidence_contract(
    release_dir: Path, build_check_contracts
) -> None:
    from test_support.microcosm_data.release_certification import (
        write_us_release_certification,
    )

    national = _as_us_national_build_folder_release(release_dir)
    evidence = national.rename(national.with_name("microcosm-us-2024-evidence"))
    for name in ("release_manifest.json", "build_manifest.json"):
        manifest = json.loads((evidence / name).read_text())
        manifest["release"] = "microcosm-us-2024-evidence"
        (evidence / name).write_text(json.dumps(manifest))
    write_us_release_certification(evidence)
    (evidence / "reform_validation.json").write_text(
        json.dumps({"out_of_sample_simulated": True})
    )

    assert release_module.complete_build_checks_at_upload(evidence)

    assert [kind for kind, _path, _kwargs in build_check_contracts] == ["evidence"]
    record = json.loads((evidence / "build_manifest.json").read_text())["build_checks"]
    assert record["command"] == PUBLICATION_COMMAND


@pytest.mark.parametrize(
    "build",
    [
        "certified-before-the-record",
        "record-of-another-build",
        "record-of-another-kind",
        "checks-recorded",
    ],
)
def test_upload_leaves_every_other_build_as_it_is(
    release_dir: Path, artifact_root: Path, build_check_contracts, build
) -> None:
    """A build certified before the record existed, one that carries
    another build's record (an annual build carries its base build's), and
    one whose checks ran and recorded themselves keep their build manifest
    byte for byte: upload checks them as before."""
    from test_support.microcosm_data.release_certification import (
        write_us_release_certification,
    )

    national = _as_us_national_build_folder_release(release_dir)
    (national / "reform_validation.json").write_text(
        json.dumps({"out_of_sample_simulated": False})
    )
    if build == "record-of-another-build":
        write_us_release_certification(
            national,
            lambda record: record.update(build="populace-us-2024-the-base-build"),
        )
    elif build == "record-of-another-kind":
        write_us_release_certification(
            national, lambda record: record.update(kind="uk_release_certification")
        )
    elif build == "checks-recorded":
        write_us_release_certification(national)
        _record_the_build_checks(national)
    manifest_path = national / "build_manifest.json"
    before = manifest_path.read_bytes()

    assert not release_module.complete_build_checks_at_upload(
        national,
        artifact_root=_microcosm_named_artifacts(artifact_root),
        allow_incomplete_reform_validation=True,
    )

    assert manifest_path.read_bytes() == before
    assert build_check_contracts == []
