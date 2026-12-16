"""The build a US certification compares a new build with (microcosm#1889).

The national release's current build, or a listed build named with
``--reference-build``; the feed and crosswalk held to the digests the build
recorded; a kept scorecard reused only when it scored the same inputs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from microcosm.build.us_runtime.certification_comparison import (
    US_CERTIFICATION_COMPARISON_FILE,
    US_COMPARISON_RELEASE_ID,
    USComparisonBuild,
    checked_crosswalk,
    checked_feed_facts,
    comparison_summary,
    resolve_us_comparison_build,
    reusable_scorecard,
    scorecard_identity,
)
from test_support.microcosm_build.us_certification_comparison import (
    CERTIFIED_BUILD,
    CERTIFIED_BYTES,
    CURRENT_BUILD,
    CURRENT_BYTES,
    EARLIER_BUILD,
    EARLIER_BYTES,
    REPO_ID,
    SCORECARD_IDENTITY,
    SCORECARD_SUMMARY,
    NationalRelease,
    fixed_now,
    scorecard,
    sha256_of,
)


@pytest.fixture
def national(tmp_path: Path, monkeypatch) -> NationalRelease:
    from microcosm.data import loader

    release = NationalRelease(tmp_path)
    monkeypatch.setattr(loader, "download_certified", release.download_certified)
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(variable, raising=False)
    return release


def _resolve(national: NationalRelease, **options):
    return resolve_us_comparison_build(
        candidate_build=options.pop("candidate_build", CERTIFIED_BUILD),
        candidate_sha256=options.pop("candidate_sha256", sha256_of(CERTIFIED_BYTES)),
        hub_download=national.hub,
        now=fixed_now,
        **options,
    )


def test_the_current_build_is_downloaded_and_recorded_as_current(national) -> None:
    path, build = _resolve(national)

    assert path.read_bytes() == CURRENT_BYTES
    assert national.downloads == [("us", 2024, None)]
    # releases.json never names a withdrawn build as current, so the current
    # build needs no second read of it.
    assert national.hub_reads == []
    assert build.record() == {
        "release": US_COMPARISON_RELEASE_ID,
        "build": CURRENT_BUILD,
        "selection": "current",
        "repo_id": REPO_ID,
        "path_in_repo": (
            f"releases/{US_COMPARISON_RELEASE_ID}/{CURRENT_BUILD}/microcosm_us_2024.h5"
        ),
        "filename": "microcosm_us_2024.h5",
        "sha256": sha256_of(CURRENT_BYTES),
        "size_bytes": len(CURRENT_BYTES),
        "built_with_model_package": {
            "name": "policyengine-us",
            "version": "2.145.3",
        },
        "built_with_core_package": {
            "name": "policyengine-core",
            "version": "3.24.1",
        },
        "resolved_at": "2026-12-04T12:00:00Z",
    }


def test_any_listed_build_can_be_named_and_is_recorded_as_pinned(national) -> None:
    """A named build is compared with even while the release has a current one."""

    path, build = _resolve(national, build=EARLIER_BUILD)

    assert path.read_bytes() == EARLIER_BYTES
    assert national.downloads == [("us", 2024, EARLIER_BUILD)]
    assert national.hub_reads == ["releases.json"]
    assert (build.build, build.selection) == (EARLIER_BUILD, "pinned")


def test_a_named_build_that_was_withdrawn_is_refused(national) -> None:
    national.withdraw(EARLIER_BUILD)

    with pytest.raises(RuntimeError) as refused:
        _resolve(national, build=EARLIER_BUILD)

    assert str(refused.value) == (
        f"{US_COMPARISON_RELEASE_ID}@{EARLIER_BUILD} has been withdrawn; "
        "certification never compares with a build that is."
    )


def test_a_release_with_no_current_build_says_how_to_name_one(national) -> None:
    national.withdraw(CURRENT_BUILD)

    with pytest.raises(RuntimeError) as refused:
        _resolve(national)

    message = str(refused.value)
    assert "has no current build" in message
    assert message.endswith("Name a listed build to compare with by --reference-build.")
    # A named build still compares.
    assert _resolve(national, build=EARLIER_BUILD)[1].selection == "pinned"


@pytest.mark.parametrize("build", [None, EARLIER_BUILD], ids=["current", "pinned"])
def test_offline_mode_is_refused_before_anything_is_read(
    national, monkeypatch, build
) -> None:
    """A cached releases.json can name a build that is no longer current, or
    miss a withdrawal, so certification compares only with what the Hub says
    now, as the UK reference resolver does."""

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    with pytest.raises(RuntimeError) as refused:
        _resolve(national, build=build)

    assert str(refused.value) == (
        "Certification compares the build with a build of "
        f"{US_COMPARISON_RELEASE_ID}, which only the Hub's releases.json can "
        "name, and HF_HUB_OFFLINE is set; unset it to certify."
    )
    assert national.downloads == []
    assert national.hub_reads == []


@pytest.mark.parametrize(
    "candidate",
    [
        {"candidate_build": CURRENT_BUILD},
        {"candidate_sha256": sha256_of(CURRENT_BYTES)},
    ],
    ids=["same build ID", "same H5 bytes"],
)
def test_the_build_being_certified_is_never_its_own_comparison(
    national, candidate
) -> None:
    with pytest.raises(RuntimeError) as refused:
        _resolve(national, **candidate)

    assert str(refused.value).startswith(
        f"{US_COMPARISON_RELEASE_ID}@{CURRENT_BUILD} is the build being certified"
    )
    assert "--reference-build" in str(refused.value)


def test_a_selection_is_current_or_pinned() -> None:
    with pytest.raises(ValueError, match="selection is one of"):
        USComparisonBuild(
            release=US_COMPARISON_RELEASE_ID,
            build=CURRENT_BUILD,
            repo_id=REPO_ID,
            path_in_repo="x.h5",
            filename="x.h5",
            sha256="0" * 64,
            size_bytes=1,
            built_with_model_package={},
            built_with_core_package={},
            resolved_at="2026-12-04T12:00:00Z",
            selection="latest",
        )


def test_the_feed_is_held_to_the_digest_the_build_recorded(tmp_path: Path) -> None:
    facts = b'{"fact": 1}\n'
    bare = tmp_path / "consumer_facts_us.jsonl"
    bare.write_bytes(facts)
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "consumer_facts.jsonl").write_bytes(facts)

    assert checked_feed_facts(bare, facts_sha256=sha256_of(facts)) == bare
    # An artifact directory is read through its facts file, as the build reads it.
    assert checked_feed_facts(artifact, facts_sha256=sha256_of(facts)) == (
        artifact / "consumer_facts.jsonl"
    )
    with pytest.raises(RuntimeError) as refused:
        checked_feed_facts(bare, facts_sha256="f" * 64)
    assert str(refused.value) == (
        f"The feed {bare} hashes to {sha256_of(facts)}, not the {'f' * 64} the "
        "build was calibrated with; pass the build's feed with --ledger-facts."
    )
    with pytest.raises(RuntimeError, match="has no facts file"):
        checked_feed_facts(tmp_path / "gone.jsonl", facts_sha256=sha256_of(facts))


def test_the_crosswalk_is_the_recorded_file_or_the_packaged_one_with_its_digest(
    tmp_path: Path,
) -> None:
    content = b"source_geography_id,target_geography_id,weight\n"
    recorded_file = tmp_path / "recorded.csv"
    recorded_file.write_bytes(content)
    packaged = tmp_path / "packaged.csv"
    packaged.write_bytes(content)
    recorded = {"path": str(recorded_file), "sha256": sha256_of(content)}

    assert checked_crosswalk(recorded, default=packaged) == recorded_file
    # The build folder moved to another machine: the packaged file serves.
    recorded_file.unlink()
    assert checked_crosswalk(recorded, default=packaged) == packaged
    packaged.write_bytes(b"another crosswalk")
    with pytest.raises(RuntimeError, match="has the SHA-256"):
        checked_crosswalk(recorded, default=packaged)
    with pytest.raises(RuntimeError, match="recorded no congressional-district"):
        checked_crosswalk(None, default=packaged)


def test_a_kept_scorecard_is_reused_only_when_it_scored_the_same_inputs(
    tmp_path: Path,
) -> None:
    kept = tmp_path / US_CERTIFICATION_COMPARISON_FILE
    assert reusable_scorecard(kept, expected=SCORECARD_IDENTITY) is None

    kept.write_text(json.dumps(scorecard()))
    assert scorecard_identity(scorecard()) == SCORECARD_IDENTITY
    assert reusable_scorecard(kept, expected=SCORECARD_IDENTITY) == scorecard()
    for changed in (
        {"candidate": "e" * 64},
        {"incumbent": "b" * 64},
        {"ledger_facts": "3" * 64},
        {"crosswalk": "4" * 64},
        {"age_targets": False},
        {"allow_unaged_dollar_targets": True},
        {"soi_population": "all-tax-units"},
        {"microcosm_commit": "e" * 40},
    ):
        kept.write_text(json.dumps(scorecard(**changed)))
        assert reusable_scorecard(kept, expected=SCORECARD_IDENTITY) is None, changed
    # A scorecard written before the choice was recorded names no population.
    unrecorded = scorecard()
    del unrecorded["yardstick"]["soi_population"]
    kept.write_text(json.dumps(unrecorded))
    assert reusable_scorecard(kept, expected=SCORECARD_IDENTITY) is None
    kept.write_text('{"schema_version"')
    assert reusable_scorecard(kept, expected=SCORECARD_IDENTITY) is None


def test_the_summary_keeps_the_scorecards_names() -> None:
    """The incumbent is the comparison build, the candidate the certified one."""

    assert comparison_summary(scorecard()) == SCORECARD_SUMMARY
