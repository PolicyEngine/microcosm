"""``microcosm-publish-release-build`` for the US releases (microcosm#1570).

Once the US repository records its builds in ``releases.json``, every US
build publishes into one of the US releases through this command. These
tests never start an emitter or reach the Hub.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from microcosm_emitter_interface import CollectorProvenance

from microcosm.build import release_publication
from microcosm.data.contract import US_RELEASES
from microcosm.data.release import BuildFolderFile
from test_support.microcosm_build.emitter import FakeEmitterClient

#: The largest US builds, the ACS local-area ones, are about 10 GB.
LARGEST_US_BUILD_BYTES = 10e9
#: The upload rate the command's waits are sized for.
UPLOAD_BITS_PER_SECOND = 20e6
#: The emitter refuses a change still pending an hour after it was handed
#: over (REQUEST_EXPIRED).
EMITTER_EXPIRY_SECONDS = 3600


def test_the_publication_wait_covers_the_emitter_expiry_and_a_us_upload() -> None:
    upload_seconds = LARGEST_US_BUILD_BYTES * 8 / UPLOAD_BITS_PER_SECOND

    assert release_publication.PUBLICATION_WAIT_SECONDS >= (
        EMITTER_EXPIRY_SECONDS + upload_seconds
    )


def test_the_command_takes_a_us_release(tmp_path, monkeypatch, capsys) -> None:
    """A directory named after a US release passes the command's first check;
    with the Hub offline the command then refuses before any emitter starts."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    release_dir = tmp_path / "microcosm-us-2024-national"
    release_dir.mkdir()

    exit_code = release_publication.main(
        [str(release_dir), "--repo-id", "policyengine/populace-us", "--promote"]
    )

    error_output = capsys.readouterr().err
    assert "does not publish into build folders" not in error_output
    assert exit_code == 1
    assert "HF_HUB_OFFLINE" in error_output


@pytest.mark.parametrize("release", sorted(US_RELEASES))
def test_every_us_release_names_its_builds_as_public_us_builds(release) -> None:
    """The collector registers the US with its public repository; a US build
    is published there, so it used no microdata whose licence keeps its
    outputs private."""
    build = "populace-us-2024-20261201T000000Z"

    assert release_publication.collector_provenance(
        release, build
    ) == CollectorProvenance(
        country_code="US", build_id=build, licensed_data=False, release=release
    )


def test_a_us_publication_names_its_build_for_the_collector(tmp_path) -> None:
    from types import SimpleNamespace

    build = "populace-us-2024-20261201T000000Z"
    manifest = tmp_path / "release_manifest.json"
    manifest.write_text("{}")
    prepared = SimpleNamespace(
        repository="policyengine/populace-us",
        release="microcosm-us-2024-national",
        build=build,
        release_role="national",
        files=(
            BuildFolderFile(
                "release_manifest.json", "release_manifest", manifest, "0" * 64, 2
            ),
        ),
    )

    request = release_publication.publication_request(prepared, make_current=True)

    assert request.collector == CollectorProvenance(
        country_code="US",
        build_id=build,
        licensed_data=False,
        release="microcosm-us-2024-national",
    )


#: A US build handed to the in-memory emitter by the promotion and
#: withdrawal tests, and the build the receipts name as current.
_US_BUILD = "populace-us-2024-20261201T000000Z"
_US_CURRENT_BUILD = "populace-us-2024-20261101T000000Z"


def test_a_us_promotion_names_its_build_for_the_collector(
    tmp_path, monkeypatch
) -> None:
    """The emitter submits the releases.json the promotion wrote under the
    US country code, as for the build's publication."""
    release = "microcosm-us-2024-national"
    release_dir = tmp_path / release
    release_dir.mkdir()
    monkeypatch.setattr(
        release_publication,
        "build_folder_identity",
        lambda _path: (_US_REPOSITORY, release, _US_BUILD),
    )
    monkeypatch.setattr(release_publication, "_repository_files", lambda _repo: [])
    client = FakeEmitterClient(release_receipts=[{"current": _US_BUILD}])

    outcome = release_publication.promote_release_build(release_dir, client=client)

    (promotion,) = client.release_requests
    assert promotion.collector == CollectorProvenance(
        country_code="US", build_id=_US_BUILD, licensed_data=False, release=release
    )
    assert client.collector_receipt_requests == [promotion.handover_id()]
    assert outcome.current


def test_a_us_withdrawal_names_its_build_for_the_collector(monkeypatch) -> None:
    release = "microcosm-us-2024-local"
    monkeypatch.setattr(release_publication, "_repository_files", lambda _repo: [])
    client = FakeEmitterClient(release_receipts=[{"current": _US_CURRENT_BUILD}])

    outcome = release_publication.withdraw_release_build(
        _US_REPOSITORY, release, _US_BUILD, client=client
    )

    (withdrawal,) = client.release_requests
    assert withdrawal.collector == CollectorProvenance(
        country_code="US", build_id=_US_BUILD, licensed_data=False, release=release
    )
    assert client.collector_receipt_requests == [withdrawal.handover_id()]
    assert outcome.withdrawn


def _prepared(release_dir):
    from types import SimpleNamespace

    return SimpleNamespace(
        release_dir=release_dir,
        repository="policyengine/populace-us",
        release=release_dir.name,
        build="populace-us-2024-recertified-20261201",
        release_role="national",
        contract_warnings=(),
    )


def _recording_hand_over(handed_over: list):
    """A stand-in for the hand-over to the emitter: it records the change and
    returns the outcome of a publication that landed, which the command then
    adds its simulation and its check of the Hub's copies to."""

    def hand_over(change, **_kwargs):
        handed_over.append(change)
        return release_publication.ReleasePublication(
            repository=change.repository,
            release=change.release,
            build=change.build,
            wanted_current=False,
            receipt={"status": "published"},
        )

    return hand_over


def test_the_command_passes_the_parent_h5_and_wheels(tmp_path, monkeypatch) -> None:
    release_dir = tmp_path / "microcosm-us-2024-national"
    release_dir.mkdir()
    passed = {}

    def prepare(path, **kwargs):
        passed.update(kwargs)
        return _prepared(path)

    monkeypatch.setattr(
        release_publication, "publication_refusal", lambda *_a, **_k: None
    )
    monkeypatch.setattr(release_publication, "prepare_build_folder_release", prepare)
    parent_h5 = tmp_path / "parent.h5"
    wheel = tmp_path / "policyengine_us-2.2.1-py3-none-any.whl"

    exit_code = release_publication.main(
        [
            str(release_dir),
            "--preflight-only",
            "--parent-h5",
            str(parent_h5),
            "--compatibility-wheel",
            str(wheel),
        ]
    )

    assert exit_code == 0
    assert passed["parent_h5"] == parent_h5
    assert passed["compatibility_wheels"] == (wheel,)


def test_the_preflight_lists_the_release_contract_warnings(
    tmp_path, monkeypatch, capsys
) -> None:
    """The preflight's verdict lists the release contract's warnings and still
    passes: a warning never refuses a build (microcosm#1301, review of
    microcosm#1307)."""
    release_dir = tmp_path / "microcosm-us-2024-national"
    release_dir.mkdir()
    contract_warnings = ("synthetic.json carries a synthetic finding",)

    def prepare(path, **_kwargs):
        prepared = _prepared(path)
        prepared.contract_warnings = contract_warnings
        return prepared

    monkeypatch.setattr(
        release_publication, "publication_refusal", lambda *_a, **_k: None
    )
    monkeypatch.setattr(release_publication, "prepare_build_folder_release", prepare)

    exit_code = release_publication.main([str(release_dir), "--preflight-only"])

    assert exit_code == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["valid"] is True
    assert verdict["published"] is False
    assert verdict["contract_warnings"] == list(contract_warnings)


def test_a_recertification_is_handed_over_only_once_its_parent_is_published(
    tmp_path, monkeypatch
) -> None:
    from microcosm.data import compatibility_recertification

    release_dir = tmp_path / "microcosm-us-2024-national"
    release_dir.mkdir()
    monkeypatch.setattr(
        release_publication,
        "build_folder_identity",
        lambda path: ("policyengine/populace-us", path.name, "b"),
    )
    monkeypatch.setattr(
        release_publication, "_refuse_pointer_files", lambda _repo: None
    )
    monkeypatch.setattr(
        release_publication,
        "prepare_build_folder_release",
        lambda path, **_kwargs: _prepared(path),
    )
    monkeypatch.setattr(release_publication, "_hub_api", lambda: object())
    monkeypatch.setattr(
        compatibility_recertification, "is_recertification", lambda _path: True
    )

    def parent_not_published(_api, _path, **_kwargs):
        raise ValueError("the parent's published manifest is not the one carried")

    monkeypatch.setattr(
        compatibility_recertification,
        "require_parent_publication",
        parent_not_published,
    )

    class NoEmitter:
        def __getattr__(self, name):
            raise AssertionError(f"the build was handed over ({name})")

    with pytest.raises(ValueError, match="published manifest"):
        release_publication.publish_release_build(
            release_dir, artifact_root=tmp_path, client=NoEmitter()
        )


class _NoEmitter:
    """A client that fails the test when anything is handed over."""

    def __getattr__(self, name):
        raise AssertionError(f"the build was handed over ({name})")


def _a_recertification_build(tmp_path, monkeypatch):
    """A national release directory whose build reads as a recertification,
    with its checks and its parent's publication passing."""
    from microcosm.data import compatibility_recertification

    release_dir = tmp_path / "microcosm-us-2024-national"
    release_dir.mkdir()
    monkeypatch.setattr(
        release_publication,
        "build_folder_identity",
        lambda path: (
            "policyengine/populace-us",
            path.name,
            "populace-us-2024-recertified-20261201",
        ),
    )
    monkeypatch.setattr(
        release_publication, "_refuse_pointer_files", lambda _repo: None
    )
    monkeypatch.setattr(
        release_publication,
        "prepare_build_folder_release",
        lambda path, **_kwargs: _prepared(path),
    )
    monkeypatch.setattr(release_publication, "_hub_api", lambda: object())
    monkeypatch.setattr(
        compatibility_recertification, "is_recertification", lambda _path: True
    )
    monkeypatch.setattr(
        compatibility_recertification,
        "require_parent_publication",
        lambda _api, _path, **_kwargs: None,
    )
    return release_dir


def test_a_recertification_is_never_published_as_current(tmp_path, monkeypatch) -> None:
    """A recertification republishes its parent's data under a wider
    compatibility claim; as with the tagged publisher, it never becomes the
    current build, and consumers load it with build=."""
    release_dir = _a_recertification_build(tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="compatibility recertification"):
        release_publication.publish_release_build(
            release_dir, artifact_root=tmp_path, make_current=True, client=_NoEmitter()
        )


def test_a_recertification_is_never_promoted(tmp_path, monkeypatch) -> None:
    release_dir = _a_recertification_build(tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="compatibility recertification"):
        release_publication.promote_release_build(release_dir, client=_NoEmitter())


#: A compatibility narrowing an earlier certification recorded.
NARROWED_RECORD = {"model": {"from": "policyengine-us>=2.2.1,<3", "to": "==2.2.1"}}
#: The versions a declared compatibility range was measured against.
MEASURED_RECORD = {"policyengine-us": {"measured": ["2.2.1"]}}


def _with_claim_records(tmp_path, monkeypatch):
    """A national release directory whose build records a narrowing and a
    claim measurement, with its checks passing."""
    from microcosm.data import source_enrichment

    release_dir = tmp_path / "microcosm-us-2024-national"
    release_dir.mkdir()
    monkeypatch.setattr(
        release_publication, "publication_refusal", lambda *_a, **_k: None
    )
    monkeypatch.setattr(
        release_publication,
        "prepare_build_folder_release",
        lambda path, **_kwargs: _prepared(path),
    )
    monkeypatch.setattr(
        source_enrichment, "recorded_narrowed_claims", lambda _path: NARROWED_RECORD
    )
    monkeypatch.setattr(
        source_enrichment, "recorded_claim_measurement", lambda _path: MEASURED_RECORD
    )
    return release_dir


def test_the_preflight_reports_the_builds_claim_records(
    tmp_path, monkeypatch, capsys
) -> None:
    """As the tagged command did, the preflight's verdict carries an
    enrichment's or recertification's recorded narrowing and claim
    measurement, and stderr says both for whoever reads it (microcosm#1570)."""
    release_dir = _with_claim_records(tmp_path, monkeypatch)

    exit_code = release_publication.main([str(release_dir), "--preflight-only"])

    output = capsys.readouterr()
    assert exit_code == 0
    verdict = json.loads(output.out)
    assert verdict["narrowed_claims"] == NARROWED_RECORD
    assert verdict["claim_measurement"] == MEASURED_RECORD
    assert "compatibility narrowing" in output.err
    assert "measured against only the versions recorded here" in output.err


def test_publication_says_the_builds_claim_records_on_stderr(
    tmp_path, monkeypatch, capsys
) -> None:
    """Publication needs no preflight first, so it says the same records."""
    from types import SimpleNamespace

    release_dir = _with_claim_records(tmp_path, monkeypatch)
    outcome = SimpleNamespace(
        as_json=lambda: {"published": True},
        explanation=lambda: "published",
        succeeded=True,
        simulation=None,
    )
    monkeypatch.setattr(
        release_publication,
        "publish_release_build",
        lambda *_args, **_kwargs: outcome,
    )

    exit_code = release_publication.main([str(release_dir)])

    error_output = capsys.readouterr().err
    assert exit_code == 0
    assert "compatibility narrowing" in error_output
    assert "measured against only the versions recorded here" in error_output


def test_the_command_takes_the_annual_release(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    release_dir = tmp_path / "microcosm-us-2024-annual"
    release_dir.mkdir()

    exit_code = release_publication.main(
        [str(release_dir), "--repo-id", "policyengine/populace-us", "--promote"]
    )

    error_output = capsys.readouterr().err
    assert "does not publish into build folders" not in error_output
    assert exit_code == 1
    assert "HF_HUB_OFFLINE" in error_output


#: The national build an annual build projects, and its dataset's SHA-256.
_BASE_BUILD = "populace-us-2024-9f1260b-20260611"
_BASE_SHA256 = "c" * 64
_US_REPOSITORY = "policyengine/populace-us"


def _annual_build_dir(tmp_path):
    """The release manifest of an annual build, the one file the Hub check reads."""
    import json

    release_dir = tmp_path / "microcosm-us-2024-annual"
    release_dir.mkdir()
    dataset = {
        "kind": "microdata",
        "path": "microcosm_us_2024.h5",
        "repo_id": _US_REPOSITORY,
        "sha256": _BASE_SHA256,
        "role": "dataset",
    }
    (release_dir / "release_manifest.json").write_text(
        json.dumps(
            {
                "release": "microcosm-us-2024-annual",
                "build": f"{_BASE_BUILD}-annual-20261110T120000Z-a1b2c3d4",
                "default_datasets": {"national": "microcosm_us_2024"},
                "metadata": {
                    "annual_projection_base": {
                        "repo_id": _US_REPOSITORY,
                        "release": "microcosm-us-2024-national",
                        "build": _BASE_BUILD,
                        "path": "microcosm_us_2024.h5",
                        "sha256": _BASE_SHA256,
                    }
                },
                "artifacts": {
                    "microcosm_us_2024": dataset,
                    "calibration_diagnostics": _CARRIED_DIAGNOSTICS,
                },
            }
        )
    )
    return release_dir


#: A file the annual build carries from its base build unchanged.
_CARRIED_DIAGNOSTICS = {
    "kind": "diagnostics",
    "path": "calibration_diagnostics.json",
    "repo_id": _US_REPOSITORY,
    "sha256": "e" * 64,
    "role": "calibration_diagnostics",
}


class _BaseOnTheHub:
    """A Hub that serves the base build's published release manifest."""

    def __init__(self, tmp_path, problem):
        self.directory = tmp_path / "hub"
        self.problem = problem
        self.requests = []

    def hf_hub_download(self, *, repo_id, filename, repo_type, revision):
        import json

        from test_support.microcosm_data.hub_errors import (
            hub_unreachable,
            missing_on_hub,
        )

        self.requests.append((repo_id, filename, repo_type, revision))
        if filename == "releases.json":
            return self._record(repo_id, filename)
        if self.problem == "absent":
            raise missing_on_hub(repo_id, filename, revision)
        if self.problem == "unreachable":
            raise RuntimeError("the Hub did not answer")
        if self.problem == "cannot_ask":
            raise hub_unreachable(repo_id, filename, revision, status_code=403)
        sha256 = "d" * 64 if self.problem == "other_sha256" else _BASE_SHA256
        diagnostics = dict(_CARRIED_DIAGNOSTICS)
        if self.problem == "other_carried_file":
            diagnostics["sha256"] = "f" * 64
        manifest = {
            "release": "microcosm-us-2024-national",
            "build": _BASE_BUILD,
            "default_datasets": {"national": "microcosm_us_2024"},
            "artifacts": {
                "microcosm_us_2024": {
                    "kind": "microdata",
                    "path": "microcosm_us_2024.h5",
                    "repo_id": repo_id,
                    "sha256": sha256,
                    "role": "dataset",
                },
                "calibration_diagnostics": diagnostics,
            },
        }
        if self.problem == "missing_carried_file":
            manifest["artifacts"]["us_source_coverage"] = {
                "kind": "diagnostics",
                "path": "us_source_coverage.json",
                "repo_id": repo_id,
                "sha256": "a" * 64,
                "role": "us_source_coverage",
            }
        local = self.directory / filename
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(json.dumps(manifest))
        return str(local)

    def _record(self, repo_id, filename):
        """``releases.json``, listing the base build (withdrawn, or not at all,
        when the problem says so) beside another, current build."""
        from microcosm_emitter_interface.releases import (
            ReleasesRecord,
            add_build,
            withdraw_build,
        )

        record = ReleasesRecord.empty()
        builds = [("an-earlier-national-build", True)]
        if self.problem != "unlisted":
            builds.append((_BASE_BUILD, False))
        for build, current in builds:
            record = add_build(
                record,
                release="microcosm-us-2024-national",
                build=build,
                release_role="national",
                published_at="2026-11-01T00:00:00+00:00",
                make_current=current,
            )
        if self.problem == "withdrawn":
            record = withdraw_build(
                record, release="microcosm-us-2024-national", build=_BASE_BUILD
            )
        local = self.directory / filename
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(record.serialize())
        return str(local)


@pytest.mark.parametrize(
    ("problem", "refusal"),
    [
        (None, None),
        # A withdrawn base build, or one releases.json no longer lists, is
        # not one to project.
        ("withdrawn", "has been withdrawn"),
        ("unlisted", "does not list"),
        ("absent", "not published"),
        ("other_sha256", "sha256"),
        ("unreachable", "did not answer"),
        # Every file the annual build carries from its base build must be the
        # published base build's (review of #1571).
        ("other_carried_file", "calibration_diagnostics"),
        ("missing_carried_file", "us_source_coverage"),
    ],
)
def test_an_annual_build_is_handed_over_only_once_its_base_build_is_published(
    tmp_path, monkeypatch, problem, refusal
) -> None:
    """The base build's release manifest, read at main from its folder, must
    declare the base-year H5's SHA-256 as its dataset before anything is handed
    to the emitter. A Hub failure other than absence propagates."""
    release_dir = _annual_build_dir(tmp_path)
    hub = _BaseOnTheHub(tmp_path, problem)
    handed_over = []
    monkeypatch.setattr(
        release_publication, "_refuse_pointer_files", lambda _repo: None
    )
    monkeypatch.setattr(
        release_publication,
        "prepare_build_folder_release",
        lambda path, **_kwargs: _prepared(path),
    )
    monkeypatch.setattr(
        release_publication,
        "publication_request",
        lambda prepared, **_kwargs: prepared,
    )
    monkeypatch.setattr(release_publication, "_hub_api", lambda: hub)
    monkeypatch.setattr(
        release_publication, "_hand_over", _recording_hand_over(handed_over)
    )

    def publish():
        return release_publication.publish_release_build(
            release_dir, artifact_root=tmp_path, client=object()
        )

    if refusal is None:
        assert publish().succeeded
        assert len(handed_over) == 1
    else:
        with pytest.raises((ValueError, RuntimeError), match=refusal):
            publish()
        assert handed_over == []
    manifest_request = (
        _US_REPOSITORY,
        f"releases/microcosm-us-2024-national/{_BASE_BUILD}/release_manifest.json",
        "dataset",
        "main",
    )
    record_request = (_US_REPOSITORY, "releases.json", "dataset", "main")
    # releases.json is read once the base build's manifest checks out.
    reads_record = problem in (None, "withdrawn", "unlisted")
    assert hub.requests == [
        manifest_request,
        *([record_request] if reads_record else []),
    ]


def test_a_hub_that_could_not_be_asked_is_not_read_as_an_unpublished_base(
    tmp_path,
) -> None:
    """huggingface_hub raises LocalEntryNotFoundError, also a FileNotFoundError,
    when it could not ask the Hub (a 403, or a 5xx after its retries). That is
    not the Hub's answer that the base build is absent, so it propagates
    instead of reading as "not published" (review of #1571)."""
    from huggingface_hub.errors import LocalEntryNotFoundError

    from microcosm.data import annual_projections

    release_dir = _annual_build_dir(tmp_path)

    with pytest.raises(LocalEntryNotFoundError):
        annual_projections.require_base_publication(
            _BaseOnTheHub(tmp_path, "cannot_ask"),
            release_dir,
            repo_id=_US_REPOSITORY,
        )


@pytest.mark.parametrize(
    ("override", "refused_file", "refused_payload"),
    [
        (
            "--allow-incomplete-reform-validation",
            "reform_validation.json",
            {"out_of_sample_simulated": False},
        ),
        (
            "--allow-missing-staging",
            "build_manifest.json",
            {
                "build": "populace-us-2024-x",
                "staging": {
                    "enabled": True,
                    "uploads_succeeded": 0,
                    "build": {"enabled": False, "reason": "--no-staging"},
                },
            },
        ),
    ],
    ids=["reform-validation", "staging"],
)
@pytest.mark.parametrize("checked", [False, True])
def test_the_command_takes_each_override_only_for_a_build_without_its_own_checks(
    tmp_path, monkeypatch, capsys, override, refused_file, refused_payload, checked
) -> None:
    """A build without a record of its own checks (one made before builds ran
    them, or a certification its final checks refused) is refused for an
    incomplete reform validation or progress uploads that never arrived, and
    publishes when upload is told to go on, without new scoring. A build whose
    checks ran when it finished recorded its overrides there; upload refuses
    an override that would lift nothing."""
    release_dir = tmp_path / "microcosm-us-2024-national"
    release_dir.mkdir()
    # A complete reform validation, which a US national build needs, unless
    # this case refuses it.
    (release_dir / "reform_validation.json").write_text(
        json.dumps({"out_of_sample_simulated": True})
    )
    (release_dir / refused_file).write_text(json.dumps(refused_payload))
    if checked:
        manifest_path = release_dir / "build_manifest.json"
        manifest = (
            json.loads(manifest_path.read_text())
            if manifest_path.is_file()
            else {"build": "populace-us-2024-x"}
        )
        manifest["build_checks"] = {
            "schema_version": 1,
            "build": "populace-us-2024-x",
            "command": "tools/certify_build.py",
            "overrides": [override],
        }
        manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setattr(
        release_publication,
        "prepare_build_folder_release",
        lambda path, **_kwargs: _prepared(path),
    )

    exit_code = release_publication.main(
        [str(release_dir), "--preflight-only", override]
    )

    error_output = capsys.readouterr().err
    if checked:
        assert exit_code == 1
        assert override in error_output
        assert "build_checks" in error_output
    else:
        assert exit_code == 0
        assert release_publication.main([str(release_dir), "--preflight-only"]) == 1
        assert override in capsys.readouterr().err


@pytest.mark.parametrize("checked", [False, True])
def test_the_command_repeats_the_reform_validation_check_only_for_an_older_build(
    tmp_path, monkeypatch, capsys, checked
) -> None:
    """A build made before its own checks ran is still refused for a reform
    validation that skipped its out-of-sample reforms; a build whose manifest
    records its own checks was judged when it finished."""
    release_dir = tmp_path / "microcosm-us-2024-national"
    release_dir.mkdir()
    (release_dir / "reform_validation.json").write_text(
        json.dumps({"out_of_sample_simulated": False})
    )
    if checked:
        (release_dir / "build_manifest.json").write_text(
            json.dumps(
                {
                    "build": "populace-us-2024-x",
                    "build_checks": {
                        "schema_version": 1,
                        "build": "populace-us-2024-x",
                        "command": "tools/certify_build.py",
                        "overrides": ["--allow-incomplete-reform-validation"],
                    },
                }
            )
        )
    monkeypatch.setattr(
        release_publication,
        "prepare_build_folder_release",
        lambda path, **_kwargs: _prepared(path),
    )

    exit_code = release_publication.main([str(release_dir), "--preflight-only"])

    error_output = capsys.readouterr().err
    if checked:
        assert exit_code == 0
    else:
        assert exit_code == 1
        assert "out_of_sample_simulated=false" in error_output


class _LocalBaseOnTheHub:
    """A Hub serving a local-area base build's published release and build
    manifests, and the ``releases.json`` that lists it."""

    def __init__(self, directory, manifest, build_manifest):
        from test_support.microcosm_data.local_annual import local_releases_record

        self.directory = directory
        self.manifests = {
            "release_manifest.json": manifest,
            "build_manifest.json": build_manifest,
            "releases.json": local_releases_record(),
        }
        self.requests = []
        self.fresh = []

    def hf_hub_download(
        self,
        *,
        repo_id,
        filename,
        repo_type,
        revision,
        cache_dir=None,
        force_download=False,
    ):
        import json

        self.requests.append((repo_id, filename, repo_type, revision))
        self.fresh.append(bool(force_download) and cache_dir is not None)
        local = Path(cache_dir or self.directory) / filename
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(json.dumps(self.manifests[local.name]))
        return str(local)


@pytest.mark.parametrize("published_sha256", [None, "d" * 64])
def test_a_local_annual_build_is_handed_over_only_once_its_local_base_is_published(
    tmp_path, monkeypatch, published_sha256
) -> None:
    """A build of microcosm-us-2024-local-annual (microcosm#922) is an annual
    build too: before the hand-over, the publisher reads its base build's
    manifest from releases/microcosm-us-2024-local/<base build>/ and requires
    the base-year H5 there."""
    from test_support.microcosm_data.local_annual import (
        LOCAL_BUILD,
        LOCAL_DATASET_KEY,
        local_annual_build_folder_of,
        local_build_folder,
        read_json,
    )

    root = tmp_path / "package"
    local = local_build_folder(root)
    published = read_json(local / "release_manifest.json")
    if published_sha256 is not None:
        published["artifacts"][LOCAL_DATASET_KEY]["sha256"] = published_sha256
    release_dir = local_annual_build_folder_of(local, root)
    hub = _LocalBaseOnTheHub(
        tmp_path / "hub", published, read_json(local / "build_manifest.json")
    )
    handed_over = []
    monkeypatch.setattr(
        release_publication, "_refuse_pointer_files", lambda _repo: None
    )
    monkeypatch.setattr(
        release_publication,
        "prepare_build_folder_release",
        lambda path, **_kwargs: _prepared(path),
    )
    monkeypatch.setattr(
        release_publication,
        "publication_request",
        lambda prepared, **_kwargs: prepared,
    )
    monkeypatch.setattr(release_publication, "_hub_api", lambda: hub)
    monkeypatch.setattr(
        release_publication, "_hand_over", _recording_hand_over(handed_over)
    )

    def publish():
        return release_publication.publish_release_build(
            release_dir, artifact_root=root, client=object()
        )

    def request(name):
        return (
            _US_REPOSITORY,
            f"releases/microcosm-us-2024-local/{LOCAL_BUILD}/{name}",
            "dataset",
            "main",
        )

    if published_sha256 is None:
        assert publish().succeeded
        assert len(handed_over) == 1
        assert hub.requests == [
            request("release_manifest.json"),
            request("build_manifest.json"),
            (_US_REPOSITORY, "releases.json", "dataset", "main"),
        ]
        # Both manifests and releases.json are read afresh, not from the
        # client's cache.
        assert hub.fresh == [True, True, True]
    else:
        with pytest.raises(ValueError, match="published base build's bytes"):
            publish()
        assert handed_over == []
        assert hub.requests == [request("release_manifest.json")]


class _StopBeforeHandOverError(Exception):
    """Raised in place of listing a build's files, once the test has seen
    what ran before."""


def test_publication_records_the_build_checks_before_it_lists_the_files(
    tmp_path, monkeypatch
) -> None:
    """A US certification whose final checks refused the scored build leaves
    its checks to upload. Publication runs and records them, with the
    overrides it was given, before it lists the build's files, so the
    build manifest it lists and hands over carries that record."""
    release = "microcosm-us-2024-national"
    release_dir = tmp_path / release
    release_dir.mkdir()
    steps: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        release_publication,
        "build_folder_identity",
        lambda _path: (_US_REPOSITORY, release, _US_BUILD),
    )
    monkeypatch.setattr(release_publication, "_repository_files", lambda _repo: [])
    monkeypatch.setattr(
        release_publication,
        "complete_build_checks_at_upload",
        lambda path, **kwargs: (
            steps.append(("build checks", {"path": path, **kwargs})) or True
        ),
    )

    def prepare(path, **_kwargs):
        steps.append(("list files", {"path": path}))
        raise _StopBeforeHandOverError

    monkeypatch.setattr(release_publication, "prepare_build_folder_release", prepare)
    artifact_root = tmp_path / "artifacts"

    with pytest.raises(_StopBeforeHandOverError):
        release_publication.publish_release_build(
            release_dir,
            artifact_root=artifact_root,
            client=_NoEmitter(),
            allow_missing_staging=True,
        )

    assert steps == [
        (
            "build checks",
            {
                "path": release_dir,
                "artifact_root": artifact_root,
                "allow_incomplete_reform_validation": False,
                "allow_missing_staging": True,
            },
        ),
        ("list files", {"path": release_dir}),
    ]


def test_the_command_gives_publication_the_overrides_it_was_given(
    tmp_path, monkeypatch
) -> None:
    release_dir = tmp_path / "microcosm-us-2024-national"
    release_dir.mkdir()
    passed = {}
    monkeypatch.setattr(
        release_publication, "publication_refusal", lambda *_a, **_k: None
    )

    def publish(_path, **kwargs):
        passed.update(kwargs)
        raise _StopBeforeHandOverError

    monkeypatch.setattr(release_publication, "publish_release_build", publish)

    with pytest.raises(_StopBeforeHandOverError):
        release_publication.main(
            [
                str(release_dir),
                "--allow-incomplete-reform-validation",
                "--allow-missing-staging",
            ]
        )

    assert passed["allow_incomplete_reform_validation"] is True
    assert passed["allow_missing_staging"] is True
