import json
from pathlib import Path

import pytest

from microcosm.data.build_checks import reform_validation_skipped, staging_undelivered
from microcosm.data.release import _non_release_artifact, publication_refusal


def _write_rv(release_dir: Path, *, out_of_sample_simulated: bool | None) -> None:
    payload: dict = {"schema_version": 1, "reforms": []}
    if out_of_sample_simulated is not None:
        payload["out_of_sample_simulated"] = out_of_sample_simulated
    (release_dir / "reform_validation.json").write_text(json.dumps(payload))


def test_skipped_detects_false_flag(tmp_path):
    _write_rv(tmp_path, out_of_sample_simulated=False)
    assert reform_validation_skipped(tmp_path) is True


def test_not_skipped_when_simulated(tmp_path):
    _write_rv(tmp_path, out_of_sample_simulated=True)
    assert reform_validation_skipped(tmp_path) is False


def test_not_skipped_when_no_reform_validation(tmp_path):
    # e.g. a UK release, which carries no reform_validation.json
    assert reform_validation_skipped(tmp_path) is False


def test_publication_refused_when_out_of_sample_skipped(tmp_path):
    """A build without a record of its own checks (one made before builds ran
    them, or a certification its final checks refused, which keeps its
    manifests) is refused here, unless upload is told to go on."""
    _write_rv(tmp_path, out_of_sample_simulated=False)

    refusal = publication_refusal(tmp_path)

    assert refusal is not None
    assert refusal.startswith("refusing to publish")
    assert "out_of_sample_simulated=false" in refusal
    assert "--allow-incomplete-reform-validation" in refusal
    assert (
        publication_refusal(tmp_path, allow_incomplete_reform_validation=True) is None
    )


def test_publication_refused_when_staging_never_arrived(tmp_path):
    """A US certification whose own progress uploads failed keeps its
    manifests without the record of its checks; upload publishes it when
    told to go on, without certifying or scoring it again."""
    _write_bm(
        tmp_path,
        {
            "build": "x",
            "staging": {
                "enabled": True,
                "uploads_succeeded": 0,
                "build": {"enabled": False, "reason": "--no-staging"},
            },
        },
    )

    refusal = publication_refusal(tmp_path)

    assert refusal is not None
    assert "staging" in refusal
    assert "--allow-missing-staging" in refusal
    assert publication_refusal(tmp_path, allow_missing_staging=True) is None
    # Each override lifts its own refusal only.
    assert (
        publication_refusal(tmp_path, allow_incomplete_reform_validation=True)
        is not None
    )


def _write_bm(release_dir: Path, manifest: dict) -> None:
    (release_dir / "build_manifest.json").write_text(json.dumps(manifest))


def _checked(manifest: dict) -> dict:
    """``manifest`` with the record a build's own checks write once they pass:
    the build refused an incomplete reform validation and undelivered progress
    uploads, or recorded the override it was given, before upload."""
    return {
        **manifest,
        "build": "x",
        "build_checks": {
            "schema_version": 1,
            "build": "x",
            "command": "tools/certify_build.py",
            "overrides": [],
        },
    }


def test_a_build_whose_own_checks_ran_is_not_refused_for_its_reform_validation(
    tmp_path,
):
    """Its reform validation was refused, or its override recorded, when the
    build finished; upload does not check it again."""
    _write_rv(tmp_path, out_of_sample_simulated=False)
    _write_bm(tmp_path, _checked({"staging": {"enabled": False, "reason": "x"}}))

    assert publication_refusal(tmp_path) is None


def test_a_recertification_is_not_refused_for_its_parent_s_reform_validation(
    tmp_path,
):
    """A compatibility recertification carries its parent's release files
    byte for byte, reform_validation.json among them, and records no checks
    of its own. Its parent passed these refusals, or recorded the override it
    was given, before it was published, and upload publishes a recertification
    only of a published parent; upload must not refuse the child for the
    parent's file."""
    from microcosm.data.compatibility_recertification import (
        RECERTIFICATION_RELEASE_TYPE,
    )

    _write_rv(tmp_path, out_of_sample_simulated=False)
    (tmp_path / "release_manifest.json").write_text(
        json.dumps({"release_type": RECERTIFICATION_RELEASE_TYPE, "build": "x"})
    )
    _write_bm(
        tmp_path,
        {"build": "x", "staging": {"enabled": False, "reason": "recertification"}},
    )

    assert publication_refusal(tmp_path) is None


@pytest.mark.parametrize("release_type", [None, "untyped", "calibration"])
@pytest.mark.parametrize(
    "release", ["microcosm-us-2024-national", "microcosm-us-2024-evidence"]
)
def test_a_us_national_build_without_its_checks_record_needs_reform_validation(
    tmp_path, release, release_type
):
    """US certification refuses a build without reform_validation.json (one
    made with --skip-reform-validation) unless told to go on. Upload repeats
    that for a US national or evidence build without the record of its
    checks, so a certification refused after it was told to go on without one
    is published only with the same override; the staging override alone does
    not lift it (review round 4 of #1882)."""
    release_dir = tmp_path / release
    release_dir.mkdir()
    # US certification writes no release_type (review round 6 of #1882).
    if release_type == "untyped":
        (release_dir / "release_manifest.json").write_text(json.dumps({"build": "x"}))
    elif release_type is not None:
        (release_dir / "release_manifest.json").write_text(
            json.dumps({"release_type": release_type, "build": "x"})
        )
    _write_bm(
        release_dir,
        {
            "build": "x",
            "staging": {
                "enabled": True,
                "uploads_succeeded": 0,
                "build": {"enabled": False, "reason": "--no-staging"},
            },
        },
    )

    refusal = publication_refusal(release_dir, allow_missing_staging=True)

    assert refusal is not None
    assert "reform_validation.json is missing" in refusal
    assert "--allow-incomplete-reform-validation" in refusal
    assert (
        publication_refusal(
            release_dir,
            allow_missing_staging=True,
            allow_incomplete_reform_validation=True,
        )
        is None
    )


def test_a_source_enrichment_of_the_national_release_needs_no_reform_validation(
    tmp_path,
):
    """A native SPM role source enrichment is published into the US national
    release with its parent's files and its parent's calibration, and never
    runs a reform validation, so upload does not ask it for
    reform_validation.json (review round 5 of #1882)."""
    from microcosm.data.source_enrichment import SOURCE_ENRICHMENT_RELEASE_TYPE

    release_dir = tmp_path / "microcosm-us-2024-national"
    release_dir.mkdir()
    (release_dir / "release_manifest.json").write_text(
        json.dumps({"release_type": SOURCE_ENRICHMENT_RELEASE_TYPE, "build": "x"})
    )
    _write_bm(
        release_dir,
        {"build": "x", "staging": {"enabled": False, "reason": "source enrichment"}},
    )

    assert publication_refusal(release_dir) is None


def test_a_release_without_reform_validation_is_not_refused_for_it(tmp_path):
    """Only US national and evidence builds write reform_validation.json."""
    release_dir = tmp_path / "microcosm-uk-2024-25-national"
    release_dir.mkdir()
    _write_bm(release_dir, {"build": "x", "staging": {"enabled": False, "reason": "x"}})

    assert publication_refusal(release_dir) is None


@pytest.mark.parametrize(
    "override",
    ["allow_incomplete_reform_validation", "allow_missing_staging"],
)
@pytest.mark.parametrize("build", ["checked", "recertification"])
def test_upload_refuses_an_override_of_a_check_it_does_not_run(
    tmp_path, override, build
):
    """Upload runs these checks only for a build without a record of its
    own. A build whose checks ran when it finished recorded its overrides
    there, and a recertification carries its published parent's files, so
    an override given to upload for either would lift nothing."""
    if build == "checked":
        _write_bm(tmp_path, _checked({"staging": {"enabled": False, "reason": "x"}}))
        reason = "build_checks"
    else:
        from microcosm.data.compatibility_recertification import (
            RECERTIFICATION_RELEASE_TYPE,
        )

        (tmp_path / "release_manifest.json").write_text(
            json.dumps({"release_type": RECERTIFICATION_RELEASE_TYPE, "build": "x"})
        )
        _write_bm(
            tmp_path,
            {"build": "x", "staging": {"enabled": False, "reason": "x"}},
        )
        reason = "recertification"
    assert publication_refusal(tmp_path) is None

    refusal = publication_refusal(tmp_path, **{override: True})

    assert refusal is not None
    assert refusal.startswith("refusing to publish")
    assert "--" + override.replace("_", "-") in refusal
    assert reason in refusal


def test_a_retried_upload_may_repeat_the_overrides_it_recorded(tmp_path):
    """Upload records the checks it ran for a US certification its final
    checks refused before it hands the build over. A retry after a failed
    hand-over may be given the overrides that record lists again; one it
    does not list would lift nothing and is refused."""
    manifest = _checked({"staging": {"enabled": True, "uploads_succeeded": 0}})
    manifest["build_checks"]["command"] = "microcosm-publish-release-build"
    manifest["build_checks"]["overrides"] = ["--allow-missing-staging"]
    _write_bm(tmp_path, manifest)

    assert publication_refusal(tmp_path) is None
    assert publication_refusal(tmp_path, allow_missing_staging=True) is None
    refusal = publication_refusal(
        tmp_path, allow_missing_staging=True, allow_incomplete_reform_validation=True
    )

    assert refusal is not None
    assert "--allow-incomplete-reform-validation" in refusal
    assert "--allow-missing-staging" not in refusal
    assert "earlier run of microcosm-publish-release-build" in refusal


def test_publication_refuses_non_release_smoke_even_after_its_own_checks(
    tmp_path,
):
    _write_bm(
        tmp_path,
        _checked(
            {
                "build_id": "uk-frs-spine-h0100-s578-x",
                "non_release": True,
                "release_posture": "non_release_smoke",
                "staging": {"enabled": False, "reason": "--no-staging"},
            }
        ),
    )
    assert _non_release_artifact(tmp_path) is True

    refusal = publication_refusal(tmp_path)

    assert refusal is not None
    assert "non-release smoke output" in refusal


def test_staging_undelivered_reads_the_manifest_not_the_country(tmp_path):
    assert staging_undelivered(tmp_path) is False

    # No staging key: a builder with no staging path, e.g. the ACS local-area
    # product. Key presence scopes the gate without an exception list.
    _write_bm(tmp_path, {"build_id": "x", "dataset": {"kind": "acs_local_area"}})
    assert staging_undelivered(tmp_path) is False

    # Present and empty: the pre-provenance shape, or a lost destination.
    _write_bm(tmp_path, {"build_id": "x", "staging": None})
    assert staging_undelivered(tmp_path) is True
    _write_bm(tmp_path, {"build_id": "x", "staging": {}})
    assert staging_undelivered(tmp_path) is True

    # A declared opt-out is a statement, not a gap.
    _write_bm(
        tmp_path,
        {"build_id": "x", "staging": {"enabled": False, "reason": "--no-staging"}},
    )
    assert staging_undelivered(tmp_path) is False

    # Enabled but nothing landed: what a run without a write token looks like.
    _write_bm(
        tmp_path,
        {
            "build_id": "x",
            "staging": {
                "enabled": True,
                "run_id": "r",
                "uploads_succeeded": 0,
            },
        },
    )
    assert staging_undelivered(tmp_path) is True

    _write_bm(
        tmp_path,
        {
            "build_id": "x",
            "staging": {
                "enabled": True,
                "run_id": "r",
                "uploads_succeeded": 9,
            },
        },
    )
    assert staging_undelivered(tmp_path) is False


def _version_2_delivery(**overrides) -> dict:
    payload = {
        "contract_version": 2,
        "enabled": True,
        "mode": "local_and_remote",
        "run_id": "uk-run",
        "configured_repository": "policyengine/populace-uk-staging",
        "upload_attempts": 4,
        "upload_successes": 4,
        "read_back": "not_requested",
        "last_error_code": None,
        "opt_out_reason": None,
    }
    payload.update(overrides)
    return payload


@pytest.mark.parametrize(
    ("delivery", "undelivered"),
    [
        (_version_2_delivery(), False),
        (_version_2_delivery(upload_attempts=0, upload_successes=0), True),
        (
            _version_2_delivery(
                mode="local_only",
                configured_repository=None,
                upload_attempts=0,
                upload_successes=0,
            ),
            True,
        ),
        (
            _version_2_delivery(
                enabled=False,
                mode="disabled",
                run_id=None,
                configured_repository=None,
                upload_attempts=0,
                upload_successes=0,
                opt_out_reason="--no-staging",
            ),
            False,
        ),
        (_version_2_delivery(contract_version=999), True),
        (_version_2_delivery(upload_attempts=1, upload_successes=2), True),
        (
            _version_2_delivery(
                upload_attempts=0,
                upload_successes=0,
                read_back="passed",
            ),
            True,
        ),
        (
            _version_2_delivery(
                read_back="failed",
                last_error_code="READ_BACK_FAILED",
            ),
            True,
        ),
        (
            _version_2_delivery(
                enabled=False,
                mode="disabled",
                run_id=None,
                configured_repository=None,
                upload_attempts=0,
                upload_successes=0,
                read_back="passed",
                opt_out_reason="--no-staging",
            ),
            True,
        ),
        (_version_2_delivery(last_error_code=["UPLOAD_FAILED"]), True),
        ({"contract_version": 2, "enabled": True}, True),
    ],
)
def test_version_2_staging_delivery_parser(tmp_path, delivery, undelivered):
    _write_bm(tmp_path, {"build_id": "x", "staging": delivery})

    assert staging_undelivered(tmp_path) is undelivered


_STAGED = {"enabled": True, "run_id": "r", "repo_id": "o/s", "uploads_succeeded": 4}
_UNDELIVERED = {
    "enabled": True,
    "run_id": "r",
    "repo_id": "o/s",
    "uploads_succeeded": 0,
}
_OPTED_OUT = {"enabled": False, "reason": "--no-staging"}


@pytest.mark.parametrize(
    ("certification", "build", "undelivered"),
    [
        # Both staged, or both declared an opt-out.
        (_STAGED, _STAGED, False),
        ({"enabled": False, "reason": "the build did not stage"}, _OPTED_OUT, False),
        # Certification opted out where its build staged.
        ({"enabled": False, "reason": "--no-staging at certification"}, _STAGED, False),
        # The build's own uploads never arrived: refused, whatever its
        # certification did (review of microcosm#1672).
        (_STAGED, _UNDELIVERED, True),
        (
            {"enabled": False, "reason": "--no-staging at certification"},
            _UNDELIVERED,
            True,
        ),
        (_STAGED, None, True),
        (_STAGED, {}, True),
        (_STAGED, {"enabled": False}, True),
        # The certification's own uploads never arrived.
        (_UNDELIVERED, _STAGED, True),
    ],
)
def test_a_separately_certified_build_needs_its_own_staging_too(
    tmp_path, certification, build, undelivered
):
    """A US national build is certified as a step of its own (microcosm#1585
    item 11): the manifest's staging block is its certification's, with the
    build's own under ``build``, and the gate reads both."""
    _write_bm(tmp_path, {"build_id": "x", "staging": {**certification, "build": build}})
    assert staging_undelivered(tmp_path) is undelivered


_V2_STAGED = _version_2_delivery()
_V2_UNDELIVERED = _version_2_delivery(upload_attempts=3, upload_successes=0)
_V2_OPTED_OUT = _version_2_delivery(
    enabled=False,
    mode="disabled",
    run_id=None,
    configured_repository=None,
    upload_attempts=0,
    upload_successes=0,
    opt_out_reason="--no-staging",
)


@pytest.mark.parametrize(
    ("certification", "build", "undelivered"),
    [
        # Both version 2, or one version 2 beside the earlier shape.
        (_V2_STAGED, _V2_STAGED, False),
        (_V2_OPTED_OUT, _V2_STAGED, False),
        (_V2_STAGED, _STAGED, False),
        (_STAGED, _V2_STAGED, False),
        (_V2_OPTED_OUT, _V2_OPTED_OUT, False),
        # The build's own version 2 uploads never arrived.
        (_V2_STAGED, _V2_UNDELIVERED, True),
        (_V2_OPTED_OUT, _V2_UNDELIVERED, True),
        (_STAGED, _version_2_delivery(contract_version=999), True),
        # The certification's own version 2 uploads never arrived.
        (_V2_UNDELIVERED, _V2_STAGED, True),
        (_V2_UNDELIVERED, _STAGED, True),
        # A version 2 block is read with its own rules inside the nesting:
        # one key too many is refused there as it is at the top level.
        ({**_V2_STAGED, "extra": 1}, _V2_STAGED, True),
        (_V2_STAGED, {**_V2_STAGED, "extra": 1}, True),
    ],
)
def test_a_separately_certified_build_reads_version_2_staging_blocks(
    tmp_path, certification, build, undelivered
):
    """Each of the two blocks a separately certified build carries, the
    certification's and the build's own under ``build``, is read with the
    rules of its own shape, version 2 included (review of #1681)."""
    _write_bm(tmp_path, {"build_id": "x", "staging": {**certification, "build": build}})
    assert staging_undelivered(tmp_path) is undelivered


def test_publication_refuses_a_certified_build_whose_own_staging_never_arrived(
    tmp_path,
):
    _write_bm(
        tmp_path,
        {
            "build_id": "x",
            "staging": {
                "enabled": False,
                "reason": "--no-staging at certification; the build staged (run r)",
                "build": _UNDELIVERED,
            },
        },
    )

    refusal = publication_refusal(tmp_path)

    assert refusal is not None
    assert "for the build itself under staging.build" in refusal
    assert "--allow-missing-staging" in refusal
    assert publication_refusal(tmp_path, allow_missing_staging=True) is None


def test_publication_refused_when_staging_never_delivered(tmp_path):
    _write_bm(
        tmp_path,
        {
            "build_id": "x",
            "staging": {
                "enabled": True,
                "run_id": "r",
                "uploads_succeeded": 0,
            },
        },
    )

    refusal = publication_refusal(tmp_path)

    assert refusal is not None
    assert refusal.startswith("refusing to publish")


def test_publication_refused_when_staging_block_is_null(tmp_path):
    _write_bm(tmp_path, {"build_id": "x", "staging": None})

    refusal = publication_refusal(tmp_path)

    assert refusal is not None
    assert refusal.startswith("refusing to publish")


def test_publication_allowed_for_a_declared_no_staging_build(tmp_path):
    _write_bm(
        tmp_path,
        {"build_id": "x", "staging": {"enabled": False, "reason": "--no-staging"}},
    )

    assert publication_refusal(tmp_path) is None


def test_publication_allowed_when_the_builder_has_no_staging_path(tmp_path):
    _write_bm(tmp_path, {"build_id": "microcosm-us-local-x", "dataset": {}})

    assert publication_refusal(tmp_path) is None


def test_a_build_whose_own_checks_ran_is_not_refused_for_its_staging(tmp_path):
    """Its progress uploads were refused, or its override recorded, when the
    build finished; upload does not check them again."""
    _write_bm(tmp_path, _checked({"build_id": "x", "staging": None}))

    assert publication_refusal(tmp_path) is None


def test_publication_proceeds_when_staging_delivered(tmp_path):
    _write_bm(
        tmp_path,
        {
            "build_id": "x",
            "staging": {
                "enabled": True,
                "run_id": "r",
                "uploads_succeeded": 9,
            },
        },
    )

    assert publication_refusal(tmp_path) is None


@pytest.mark.parametrize(
    ("delivery", "refused"),
    [
        (_version_2_delivery(), False),
        (_version_2_delivery(upload_attempts=0, upload_successes=0), True),
        (
            _version_2_delivery(
                mode="local_only",
                configured_repository=None,
                upload_attempts=0,
                upload_successes=0,
            ),
            True,
        ),
        (
            _version_2_delivery(
                enabled=False,
                mode="disabled",
                run_id=None,
                configured_repository=None,
                upload_attempts=0,
                upload_successes=0,
                opt_out_reason="--no-staging",
            ),
            False,
        ),
    ],
)
def test_version_2_publication_decisions(tmp_path, delivery, refused):
    _write_bm(tmp_path, {"build_id": "x", "staging": delivery})

    assert (publication_refusal(tmp_path) is not None) is refused


def test_version_2_local_only_is_judged_by_the_build_s_own_checks(tmp_path):
    local_only = {
        "build_id": "x",
        "staging": _version_2_delivery(
            mode="local_only",
            configured_repository=None,
            upload_attempts=0,
            upload_successes=0,
        ),
    }
    _write_bm(tmp_path, local_only)
    assert publication_refusal(tmp_path) is not None

    _write_bm(tmp_path, _checked(local_only))
    assert publication_refusal(tmp_path) is None
