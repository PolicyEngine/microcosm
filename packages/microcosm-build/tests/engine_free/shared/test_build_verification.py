"""The build verification command, ``microcosm-verify-release-build`` (3.1 · 1).

It turns a build folder of one of the four verified releases into
``check_results.json`` (every build part as its own file recorded it, then
the promotion part it runs) and ``verification_report.json``, lists both in
the folder's ``release_manifest.json`` and refreshes its checksum ledger.
Exit 0 when the report passes, 1 when it fails (both files written), 2 when
it refuses (nothing written).

Every test but the release contract's verifies a folder from
``verification_folders``: a stored build of the release, its part files, a
checkout whose bare ``origin`` holds the build's commit, and a fake Hub with
the release's current build. The release contract's test verifies a folder
the release contract's own tests build. Nothing reaches the network.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import date
from pathlib import Path
from types import ModuleType

import pytest

from microcosm.build import build_verification
from microcosm.build.build_verification import (
    CheckGroupModes,
    main,
    parse_check_group_modes,
    release_is_verified,
)
from microcosm.data import ReleaseContractError, validate_release_dir
from microcosm.data.registry import spec_for_release
from microcosm.diagnostics import CheckResultsV1, VerificationReportV1
from test_support.microcosm_build.verification_folders import (
    BE_RELEASES,
    CHECK_PARTS,
    CURRENT_BUILD,
    FAILING_ERROR,
    PASSING_ERROR,
    RELEASES,
    BuildFolder,
    FakeHub,
    part_document,
    release_repository,
    releases_record,
    verifying_checkout,
    write_build_folder,
)
from test_support.microcosm_data.hub_errors import hub_unreachable, repository_missing
from test_support.microcosm_data.release_certification import (
    write_us_release_certification,
)
from test_support.paths import paths_for

CASES = sorted(RELEASES)
#: The promotion part each release's verification runs.
PROMOTION_PART = {
    "us_national": "national_promotion",
    "uk_national": "national_promotion",
    "us_local": "local_promotion",
    "uk_local": "local_promotion",
}
#: The entry of each release's comparison with its current build.
COMPARISON_ENTRY = {
    "us_national": "us_national_current_build_comparison",
    "us_local": "us_local_current_build_comparison",
    "uk_national": "uk_national_current_build_comparison",
    "uk_local": "uk_local_current_build_comparison",
}
WRITTEN = ("check_results.json", "verification_report.json")


@pytest.fixture
def verify(monkeypatch):
    """Run the command on a folder, with its fake Hub and checkout."""

    def run(folder: BuildFolder, *extra: str) -> int:
        monkeypatch.setattr(
            build_verification,
            "huggingface_download_function",
            lambda: folder.hub.download,
        )
        monkeypatch.setattr(
            build_verification, "default_checkout", lambda: folder.checkout.path
        )
        return main([*folder.arguments(), *extra])

    return run


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _report(folder: BuildFolder) -> dict:
    return _json(folder.release_dir / "verification_report.json")


def _results(folder: BuildFolder) -> dict:
    return _json(folder.release_dir / "check_results.json")


def _outcomes(results: dict, part: str) -> dict[str, dict]:
    (found,) = [item for item in results["parts"] if item["part"] == part]
    return {
        outcome["entry"]: outcome
        for stage in found["stages"]
        for outcome in stage["outcomes"]
    }


def _nothing_written(folder: BuildFolder, manifest_before: bytes) -> None:
    for name in WRITTEN:
        assert not (folder.release_dir / name).exists(), name
    assert (
        folder.release_dir / "release_manifest.json"
    ).read_bytes() == manifest_before


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# The four releases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES)
def test_each_release_fixture_verifies(tmp_path, verify, case):
    folder = write_build_folder(tmp_path, case)

    assert verify(folder) == 0

    results = CheckResultsV1.model_validate(_results(folder))
    report = VerificationReportV1.model_validate(_report(folder))
    assert report.verdict == "passed"
    assert report.release == folder.release
    assert report.build_commit == folder.commit
    assert report.verification_commit == folder.checkout.head
    assert [part.part for part in results.parts] == [
        *CHECK_PARTS[folder.release],
        PROMOTION_PART[case],
    ]
    manifest = _json(folder.release_dir / "release_manifest.json")
    for role, name in (
        ("check_results", "check_results.json"),
        ("verification_report", "verification_report.json"),
    ):
        artifact = manifest["artifacts"][role]
        assert artifact["role"] == role
        assert artifact["path"] == name
        assert artifact["sha256"] == _sha256(folder.release_dir / name)
    ledger = (folder.release_dir / "sha256sums.txt").read_text().splitlines()
    for name in ("release_manifest.json", *WRITTEN):
        assert f"{_sha256(folder.release_dir / name)}  {name}" in ledger
    assert report.check_results.sha256 == _sha256(
        folder.release_dir / "check_results.json"
    )


def test_parts_are_copied_as_recorded(tmp_path, verify):
    # A part made at another commit records another digest of us/checks.json
    # than the verifying checkout's; verification copies it as it is.
    folder = write_build_folder(tmp_path, "us_national")
    document = part_document(folder.release, "national", policy_sha256="e" * 64)
    folder.write_part("national", document)
    recorded = {name: folder.part(name) for name in CHECK_PARTS[folder.release]}

    assert verify(folder) == 0

    copied = {part["part"]: part for part in _results(folder)["parts"]}
    for name, part in recorded.items():
        assert copied[name] == part
    assert copied["national"]["run"]["policy_sha256"] == "e" * 64


def test_parts_from_another_run_are_copied_after_the_build_parts(tmp_path, verify):
    folder = write_build_folder(tmp_path, "us_national", extra_parts=("base", "pool"))

    assert verify(folder) == 0

    assert [part["part"] for part in _results(folder)["parts"]] == [
        "national",
        "national_release",
        "base",
        "pool",
        "national_promotion",
    ]


def test_a_missing_listed_part_is_refused(tmp_path, verify, capsys):
    folder = write_build_folder(tmp_path, "uk_national")
    del folder.part_files["national_feed"]
    before = (folder.release_dir / "release_manifest.json").read_bytes()

    assert verify(folder) == 2

    _nothing_written(folder, before)
    assert "national_feed" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("problem", "refusal"),
    [
        pytest.param(
            "another_country",
            "holds check results of country 'uk', not 'us'",
            id="another_country",
        ),
        pytest.param("given_twice", "part 'local' is given twice", id="given_twice"),
        pytest.param(
            "promotion_part",
            "holds the promotion part 'local_promotion'",
            id="promotion_part",
        ),
        pytest.param(
            "digest_differs",
            "did not run under this build's check entries",
            id="digest_differs",
        ),
        pytest.param("unfinished", "is not finished", id="unfinished"),
    ],
)
def test_a_part_that_is_not_the_builds_is_refused(
    tmp_path, verify, capsys, problem, refusal
):
    # Each case names the refusal that ran: the promotion part, for one, is
    # also not listed, and is refused as a promotion part first.
    folder = write_build_folder(tmp_path, "us_local")
    before = (folder.release_dir / "release_manifest.json").read_bytes()
    extra: tuple[str, ...] = ()
    if problem == "another_country":
        document = part_document(folder.release, "local", country="uk")
        folder.part_files["local"].write_text(json.dumps(document))
    elif problem == "given_twice":
        extra = ("--part-results", str(folder.part_files["local"]))
    elif problem == "promotion_part":
        folder.write_part(
            "local_promotion", part_document(folder.release, "local_promotion")
        )
    elif problem == "digest_differs":
        document = part_document(folder.release, "local", policy_sha256="f" * 64)
        folder.part_files["local"].write_text(json.dumps(document))
    else:
        document = part_document(folder.release, "local")
        document["parts"][0]["finished"] = False
        folder.part_files["local"].write_text(json.dumps(document))

    assert verify(folder, *extra) == 2

    _nothing_written(folder, before)
    assert refusal in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


def test_build_mode_is_the_least_strict_part_mode(tmp_path, verify):
    folder = write_build_folder(
        tmp_path,
        "uk_national",
        parts={"national_feed": {"mode": "report"}},
        extra_parts=("spine",),
    )

    assert verify(folder) == 0

    groups = _report(folder)["groups"]
    assert groups["build"]["mode"] == "report"
    assert groups["promotion"]["mode"] == "enforce"


@pytest.mark.parametrize(
    "checks",
    [["enforce"], ["report"], ["skip"], ["build=report", "promotion=skip"]],
    ids=["enforce", "report", "skip", "build=report promotion=skip"],
)
def test_checks_forms(tmp_path, verify, checks):
    expected = parse_check_group_modes(checks)
    build_mode = expected.build or "enforce"
    folder = write_build_folder(
        tmp_path,
        "us_national",
        parts={
            part: {"mode": build_mode}
            for part in CHECK_PARTS["microcosm-us-2024-national"]
        },
    )

    code = verify(folder, "--checks", *checks)

    groups = _report(folder)["groups"]
    assert groups["build"]["mode"] == build_mode
    assert groups["promotion"]["mode"] == expected.promotion
    promotion = _results(folder)["parts"][-1]
    assert promotion["part"] == "national_promotion"
    assert promotion["run"]["mode"] == expected.promotion
    skipped = "skip" in (build_mode, expected.promotion)
    assert code == (1 if skipped else 0)
    if expected.promotion == "skip":
        assert promotion["stages"] == []
        assert groups["promotion"]["verdict"] == "failed"
        # No current build is read for a promotion part that runs nothing.
        assert folder.hub.downloads == []


def test_a_build_mode_the_parts_did_not_run_in_is_refused(tmp_path, verify, capsys):
    folder = write_build_folder(tmp_path, "us_local")
    before = (folder.release_dir / "release_manifest.json").read_bytes()

    assert verify(folder, "--checks", "build=report") == 2

    _nothing_written(folder, before)
    assert "enforce" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([], CheckGroupModes(build=None, promotion="enforce")),
        (["report"], CheckGroupModes(build="report", promotion="report")),
        (["promotion=skip"], CheckGroupModes(build=None, promotion="skip")),
        (
            ["build=skip", "promotion=report"],
            CheckGroupModes(build="skip", promotion="report"),
        ),
    ],
)
def test_parse_check_group_modes(values, expected):
    assert parse_check_group_modes(values) == expected


@pytest.mark.parametrize(
    "values",
    [
        ["enforce", "build=report"],
        ["build=report", "build=skip"],
        ["strict"],
        ["build=strict"],
        ["deploy=enforce"],
        ["enforce", "report"],
    ],
)
def test_parse_check_group_modes_refuses(values):
    with pytest.raises(ValueError):
        parse_check_group_modes(values)


# ---------------------------------------------------------------------------
# The promotion part
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("country", ["us", "uk"])
def test_a_pinned_reference_fails_promotion(tmp_path, verify, country):
    folder = write_build_folder(tmp_path, f"{country}_national", selection="pinned")

    assert verify(folder) == 1

    outcome = _outcomes(_results(folder), "national_promotion")[
        f"{country}_national_reference_is_current_build"
    ]
    assert outcome["status"] == "failed"
    assert outcome["blocking"] is True
    report = _report(folder)
    assert report["groups"]["promotion"]["blocking"] == [
        f"{country}_national_reference_is_current_build"
    ]
    assert report["groups"]["build"]["verdict"] == "passed"


def test_a_build_off_main_fails_promotion(tmp_path, verify):
    folder = write_build_folder(tmp_path, "uk_local", on_main=False)

    assert verify(folder) == 1

    outcome = _outcomes(_results(folder), "local_promotion")[
        "uk_local_build_commit_on_main"
    ]
    assert outcome["status"] == "failed"
    assert folder.commit in outcome["failures"][0]


@pytest.mark.parametrize("case", CASES)
def test_the_current_build_is_read_by_path(tmp_path, verify, case):
    # The current build's release manifest lists no build_manifest artifact,
    # as the release manifests of new UK national, UK local-area and US
    # local-area builds don't; the command reads the file by its path.
    folder = write_build_folder(tmp_path, case)
    repository = spec_for_release(folder.release).hf_repo
    current_manifest = _json(
        folder.hub.files[
            (
                repository,
                f"releases/{folder.release}/{CURRENT_BUILD}/release_manifest.json",
            )
        ]
    )
    assert "build_manifest" not in current_manifest["artifacts"]

    assert verify(folder) == 0

    outcome = _outcomes(_results(folder), PROMOTION_PART[case])[COMPARISON_ENTRY[case]]
    assert outcome["status"] == "passed"
    assert outcome["details"]["current_build"] == CURRENT_BUILD


@pytest.mark.parametrize("case", CASES)
def test_a_worse_build_fails_its_comparison(tmp_path, verify, case):
    folder = write_build_folder(tmp_path, case, error=FAILING_ERROR)

    assert verify(folder) == 1

    outcome = _outcomes(_results(folder), PROMOTION_PART[case])[COMPARISON_ENTRY[case]]
    assert outcome["status"] == "failed"
    assert _report(folder)["groups"]["promotion"]["blocking"] == [
        COMPARISON_ENTRY[case]
    ]


@pytest.mark.parametrize(
    "problem", ["missing_file", "download_error", "no_current_build"]
)
def test_an_unreadable_current_build_is_evidence_absent(tmp_path, verify, problem):
    folder = write_build_folder(
        tmp_path, "uk_national", current=problem != "no_current_build"
    )
    current_folder = f"releases/{folder.release}/{CURRENT_BUILD}"
    repository = spec_for_release(folder.release).hf_repo
    if problem == "missing_file":
        folder.hub.remove(repository, f"{current_folder}/calibration_diagnostics.json")
        expected = "calibration_diagnostics.json"
    elif problem == "download_error":
        folder.hub.fail[f"{current_folder}/calibration_diagnostics.json"] = (
            hub_unreachable(
                repository, f"{current_folder}/calibration_diagnostics.json"
            )
        )
        expected = "calibration_diagnostics.json"
    else:
        expected = "releases.json names no current build"

    assert verify(folder) == 1

    outcome = _outcomes(_results(folder), "national_promotion")[
        "uk_national_current_build_comparison"
    ]
    assert outcome["status"] == "evidence_absent"
    assert expected in outcome["reason"]
    report = _report(folder)
    assert (
        "uk_national_current_build_comparison"
        in report["groups"]["promotion"]["blocking"]
    )
    assert report["groups"]["promotion"]["verdict"] == "failed"
    for name in WRITTEN:
        assert (folder.release_dir / name).is_file()


def test_a_releases_record_the_hub_cannot_give_is_not_read_from_the_cache(
    tmp_path, verify
):
    # hf_hub_download answers a request the Hub can't serve (no network, a
    # 401 or 403, a server error, offline mode) with the copy an earlier read
    # left in the cache, without raising. That copy may name a build that is
    # no longer current, so the release record is read afresh, and a record
    # the Hub can't give is missing evidence.
    folder = write_build_folder(tmp_path, "us_national")
    repository = spec_for_release(folder.release).hf_repo
    folder.hub.cached["releases.json"] = folder.hub.files[(repository, "releases.json")]
    folder.hub.fail["releases.json"] = hub_unreachable(repository, "releases.json")

    assert verify(folder) == 1

    outcome = _outcomes(_results(folder), "national_promotion")[
        "us_national_current_build_comparison"
    ]
    assert outcome["status"] == "evidence_absent"
    assert "releases.json" in outcome["reason"]
    current_folder = f"releases/{folder.release}/{CURRENT_BUILD}/"
    assert not [
        name for name in folder.hub.downloads if name.startswith(current_folder)
    ]


def test_one_unanswered_request_for_the_releases_record_is_asked_again(
    tmp_path, verify
):
    # hf_hub_download asks the Hub once more when its first request goes
    # unanswered and it has no cached copy, but not with force_download: the
    # record is read into a cache of the command's own, which starts empty.
    folder = write_build_folder(tmp_path, "us_national")
    folder.hub.unanswered_once.add("releases.json")

    assert verify(folder) == 0

    outcome = _outcomes(_results(folder), "national_promotion")[
        "us_national_current_build_comparison"
    ]
    assert outcome["status"] == "passed"


def test_a_releases_record_the_hub_cannot_give_names_the_cause(tmp_path, verify):
    folder = write_build_folder(tmp_path, "us_national")
    repository = spec_for_release(folder.release).hf_repo
    folder.hub.fail["releases.json"] = hub_unreachable(
        repository, "releases.json", status_code=503
    )

    assert verify(folder) == 1

    reason = _outcomes(_results(folder), "national_promotion")[
        "us_national_current_build_comparison"
    ]["reason"]
    assert "releases.json" in reason
    assert "503 Server Error" in reason


def test_both_reads_of_the_releases_record_use_the_commands_own_cache(tmp_path, verify):
    # The command reads the record, and so does the loader's
    # resolve_certified; neither may read a copy an earlier read cached.
    folder = write_build_folder(tmp_path, "us_national")

    assert verify(folder) == 0

    record_reads = [
        cache_dir
        for filename, cache_dir in folder.hub.cache_dirs
        if filename == "releases.json"
    ]
    assert len(record_reads) == 2
    assert all(cache_dir is not None for cache_dir in record_reads)
    assert not any(Path(cache_dir).exists() for cache_dir in record_reads)


def test_a_reason_keeps_no_signed_address(tmp_path, verify):
    # A file the Hub serves by redirect comes from a signed storage address;
    # a failed download's message may hold it, and reasons are published.
    folder = write_build_folder(tmp_path, "us_national")
    repository = spec_for_release(folder.release).hf_repo
    diagnostics = (
        f"releases/{folder.release}/{CURRENT_BUILD}/calibration_diagnostics.json"
    )
    folder.hub.fail[diagnostics] = hub_unreachable(repository, diagnostics)
    folder.hub.fail[diagnostics].__cause__ = OSError(
        "403 Forbidden for url "
        "'https://storage.example.invalid/blob?X-Amz-Signature=secret&Expires=1'"
    )

    assert verify(folder) == 1

    reason = _outcomes(_results(folder), "national_promotion")[
        "us_national_current_build_comparison"
    ]["reason"]
    assert "https://storage.example.invalid/blob" in reason
    assert "X-Amz-Signature" not in reason
    assert "secret" not in reason


def test_the_candidates_local_part_gives_its_effective_sample_sizes(tmp_path, verify):
    # The candidate folder has no check_results.json at verification time:
    # its local part comes from --part-results.
    from test_support.microcosm_build.stored_build_fixtures import (
        us_effective_sample_sizes,
        us_local_check_results,
    )

    folder = write_build_folder(tmp_path, "us_local")
    assert not (folder.release_dir / "check_results.json").exists()
    sizes = us_effective_sample_sizes(scale=0.5)
    document = us_local_check_results(sizes)
    document["parts"][0]["run"]["policy_sha256"] = folder.part("local")["run"][
        "policy_sha256"
    ]
    folder.write_part("local", document)

    assert verify(folder) == 0

    sizes_detail = _outcomes(_results(folder), "local_promotion")[
        "us_local_current_build_comparison"
    ]["details"]["effective_sample_size"]
    assert sizes_detail["candidate"]["present"] is True
    assert sizes_detail["reference"]["present"] is True
    # The candidate's sizes are half the current build's in every area.
    levels = sizes_detail["comparison"]["by_level"]
    assert levels["state"]["areas_in_both"] == 2
    assert levels["state"]["reference_higher_count"] == 2
    assert levels["congressional_district"]["areas_in_both"] == 3
    assert levels["congressional_district"]["reference_higher_count"] == 3


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


def test_a_write_that_fails_leaves_the_folder_as_it_was(
    tmp_path, verify, monkeypatch, capsys
):
    # The four files are written to temporary files first and moved into
    # place only once all are written; an error the command did not foresee
    # exits 2, never 1, which means a failed report was written.
    folder = write_build_folder(tmp_path, "us_national")
    before = {path.name: path.read_bytes() for path in folder.release_dir.iterdir()}
    write_bytes = Path.write_bytes

    def disk_full_for_the_ledger(self, data):
        if self.name.startswith(".sha256sums.txt"):
            raise OSError(28, "No space left on device")
        return write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", disk_full_for_the_ledger)

    assert verify(folder) == 2

    after = {path.name: path.read_bytes() for path in folder.release_dir.iterdir()}
    assert after == before
    assert "No space left on device" in capsys.readouterr().err


def test_a_ledger_line_in_binary_form_gets_the_new_digest(tmp_path, verify):
    # sha256sum -b writes "<digest> *<name>"; the ledger keeps one line for
    # each file.
    folder = write_build_folder(tmp_path, "us_national")
    # A second line for the file, and no final newline, change nothing.
    ledger = folder.release_dir / "sha256sums.txt"
    ledger.write_text(
        ledger.read_text()
        + f"{'0' * 64} *check_results.json\n"
        + f"{'1' * 64}  check_results.json"
    )

    assert verify(folder) == 0

    lines = [
        text
        for text in ledger.read_text().splitlines()
        if text.endswith("check_results.json")
    ]
    assert lines == [
        f"{_sha256(folder.release_dir / 'check_results.json')}  check_results.json"
    ]


def test_a_folder_without_a_ledger_gains_none(tmp_path, verify):
    folder = write_build_folder(tmp_path, "us_national")
    (folder.release_dir / "sha256sums.txt").unlink()

    assert verify(folder) == 0

    assert not (folder.release_dir / "sha256sums.txt").exists()
    temporary_files = [
        path.name for path in folder.release_dir.iterdir() if path.name.startswith(".")
    ]
    assert temporary_files == []


def test_a_data_file_outside_the_folder_is_read_from_the_artifact_root(
    tmp_path, verify
):
    folder = write_build_folder(tmp_path, "us_national")
    manifest = _json(folder.release_dir / "release_manifest.json")
    (dataset,) = [
        entry for entry in manifest["artifacts"].values() if entry["role"] == "dataset"
    ]
    moved = folder.artifact_root / dataset["path"]
    moved.parent.mkdir(parents=True, exist_ok=True)
    (folder.release_dir / dataset["path"]).rename(moved)

    assert verify(folder) == 0

    assert {"path": dataset["path"], "sha256": dataset["sha256"]} in _report(folder)[
        "data_files"
    ]


def test_a_failed_build_is_reported_failed(tmp_path, verify):
    folder = write_build_folder(
        tmp_path, "us_national", parts={"national": {"blocking": True}}
    )

    assert verify(folder) == 1

    report = VerificationReportV1.model_validate(_report(folder))
    assert report.verdict == "failed"
    assert report.groups.build.blocking == ["us_national_fixture_may_fail"]
    assert report.groups.promotion.verdict == "passed"
    for name in WRITTEN:
        assert (folder.release_dir / name).is_file()


def test_waived_outcomes_are_listed(tmp_path, verify):
    folder = write_build_folder(tmp_path, "us_local", parts={"local": {"waived": True}})

    assert verify(folder) == 0

    assert _report(folder)["groups"]["build"]["waived"] == ["us_local_fixture_may_fail"]


def test_a_report_over_the_collector_limit_is_refused(tmp_path, verify, monkeypatch):
    folder = write_build_folder(tmp_path, "us_local")
    before = (folder.release_dir / "release_manifest.json").read_bytes()
    monkeypatch.setattr(build_verification, "VERIFICATION_REPORT_MAX_BYTES", 200)

    assert verify(folder) == 2

    _nothing_written(folder, before)


def test_a_data_file_that_differs_from_its_manifest_is_refused(tmp_path, verify):
    folder = write_build_folder(tmp_path, "uk_local")
    (folder.release_dir / "microcosm_uk_2024_25_dense.h5").write_bytes(b"changed")
    before = (folder.release_dir / "release_manifest.json").read_bytes()

    assert verify(folder) == 2

    _nothing_written(folder, before)


def test_a_verified_folder_verifies_again(tmp_path, verify):
    folder = write_build_folder(tmp_path, "uk_local")
    assert verify(folder) == 0
    first = _report(folder)

    assert verify(folder) == 0

    second = _report(folder)
    assert second["data_files"] == first["data_files"]
    paths = [item["path"] for item in second["data_files"]]
    assert not set(paths) & set(WRITTEN)


# ---------------------------------------------------------------------------
# Which folders are verified
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES)
def test_the_four_releases_are_verified(tmp_path, case):
    folder = write_build_folder(tmp_path, case)

    assert release_is_verified(folder.release_dir)


def test_a_source_enrichment_build_is_not_verified(tmp_path):
    folder = write_build_folder(tmp_path, "us_national")
    path = folder.release_dir / "release_manifest.json"
    manifest = _json(path)
    manifest["release_type"] = "source_enrichment"
    path.write_text(json.dumps(manifest))

    assert not release_is_verified(folder.release_dir)


def _as_source_enrichment(folder: BuildFolder, release: str) -> BuildFolder:
    """The folder as a source-enrichment build of ``release``: its one part
    is ``source_enrichment``, which its build manifest lists."""

    import shutil

    from test_support.microcosm_build.verification_folders import _ledger

    release_dir = folder.release_dir
    if release != folder.release:
        release_dir = folder.release_dir.parent / release
        shutil.copytree(folder.release_dir, release_dir)
    manifest_path = release_dir / "release_manifest.json"
    manifest = _json(manifest_path)
    manifest.update(release=release, release_type="source_enrichment")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    document = part_document(folder.release, "source_enrichment")
    part_file = release_dir.parent / "parts" / "source_enrichment.check_results.json"
    part_file.write_text(json.dumps(document, indent=2) + "\n")
    build_manifest_path = release_dir / "build_manifest.json"
    build_manifest = _json(build_manifest_path)
    build_manifest["release"] = release
    build_manifest["release_type"] = "source_enrichment"
    build_manifest["code"]["check_parts"] = {
        "source_enrichment": document["parts"][0]["run"]["policy_sha256"]
    }
    build_manifest_path.write_text(json.dumps(build_manifest, indent=2) + "\n")
    _ledger(release_dir)
    return BuildFolder(
        release=release,
        release_dir=release_dir,
        artifact_root=folder.artifact_root,
        part_files={"source_enrichment": part_file},
        hub=folder.hub,
        checkout=folder.checkout,
        commit=folder.commit,
    )


@pytest.mark.parametrize(
    "release", ["microcosm-us-2024-national", "microcosm-us-2024-receipt-donor"]
)
def test_a_source_enrichment_report_skips_promotion(tmp_path, verify, release):
    """A source-enrichment build of either kind is verified with its promotion
    group skipped: no promotion part runs, so the report fails, and its
    build group decides the upload (tracker task 3.1 · 10)."""

    folder = _as_source_enrichment(write_build_folder(tmp_path, "us_national"), release)

    assert verify(folder, "--checks", "build=enforce", "promotion=skip") == 1

    results = CheckResultsV1.model_validate(_results(folder))
    report = VerificationReportV1.model_validate(_report(folder))
    assert [part.part for part in results.parts] == ["source_enrichment"]
    assert (report.release, report.country) == (release, "us")
    assert report.verdict == "failed"
    assert report.release_candidate is True
    assert report.groups.build.verdict == "passed"
    assert report.groups.promotion.model_dump() == {
        "mode": "skip",
        "verdict": "failed",
        "entries": 0,
        "blocking": [],
        "waived": [],
    }


@pytest.mark.parametrize("checks", [(), ("promotion=enforce",), ("report",)])
def test_a_source_enrichment_whose_promotion_is_not_skipped_is_refused(
    tmp_path, verify, capsys, checks
):
    folder = _as_source_enrichment(
        write_build_folder(tmp_path, "us_national"), "microcosm-us-2024-national"
    )
    before = (folder.release_dir / "release_manifest.json").read_bytes()

    assert verify(folder, *(("--checks", *checks) if checks else ())) == 2

    error = capsys.readouterr().err
    assert "--checks promotion=skip" in error
    assert "microcosm-promote-release-build" in error
    _nothing_written(folder, before)


def test_a_source_enrichment_build_is_still_not_a_verified_release(tmp_path):
    """Upload and promotion keep treating it as before (3.1 · 4): it is never
    made current without --make-current or a forced promotion."""

    folder = _as_source_enrichment(
        write_build_folder(tmp_path, "us_national"), "microcosm-us-2024-receipt-donor"
    )

    assert not release_is_verified(folder.release_dir)


@pytest.mark.parametrize(
    "release",
    [
        "microcosm-us-2024-evidence",
        "microcosm-us-2024-receipt-donor",
        "microcosm-us-2024-annual",
        # Neither of Belgium's two releases: another population year.
        "microcosm-be-2024-national",
    ],
)
def test_other_releases_are_not_verified(tmp_path, release):
    folder = tmp_path / release
    folder.mkdir()
    (folder / "release_manifest.json").write_text(
        json.dumps({"release": release, "build": "a-build", "artifacts": {}})
    )

    assert not release_is_verified(folder)
    assert main([str(folder)]) == 2


# ---------------------------------------------------------------------------
# The check files and the installed command
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("country", ["us", "uk"])
def test_each_promotion_part_checks_provenance_before_the_comparison(country):
    from microcosm.build.country_spec import load_gates_manifest

    gates = load_gates_manifest(country)
    for part, entries in (
        (
            "national_promotion",
            {
                f"{country}_national_build_commit_on_main",
                f"{country}_national_reference_is_current_build",
            },
        ),
        ("local_promotion", {f"{country}_local_build_commit_on_main"}),
    ):
        stages = [stage for stage in gates.phases if stage.startswith(f"{part}.")]
        assert stages[:2] == [f"{part}.provenance", f"{part}.current_build"]
        assert gates.group_of(f"{part}.provenance") == "promotion"
        declared = {
            entry.id: entry
            for entry in gates.gates
            if entry.phase == f"{part}.provenance"
        }
        assert set(declared) == entries
        for entry in declared.values():
            assert entry.criticality == "release_blocking"
            assert entry.evidence_absent_blocks is True


def test_the_command_is_installed():
    import tomllib

    # The first pyproject.toml above the module is microcosm-build's.
    pyproject = next(
        folder / "pyproject.toml"
        for folder in Path(build_verification.__file__).parents
        if (folder / "pyproject.toml").is_file()
    )
    scripts = tomllib.loads(pyproject.read_text())["project"]["scripts"]
    assert (
        scripts["microcosm-verify-release-build"]
        == "microcosm.build.build_verification:main"
    )


# ---------------------------------------------------------------------------
# The release contract
# ---------------------------------------------------------------------------

#: microcosm-data's tests, whose contract tests build a folder of each
#: release that the release contract accepts.
_DATA_TESTS = paths_for("microcosm-data").tests


def _contract_tests(relative_path: str) -> ModuleType:
    """One of microcosm-data's contract test modules, for its folder builders.

    The suite runs with ``--import-mode=importlib``, where one test module
    cannot import another, so the module is loaded by its path under a name
    of its own; the tests it holds are not collected from here.
    """

    module_name = "_verified_folder_builders_" + Path(relative_path).stem
    loaded = sys.modules.get(module_name)
    if loaded is not None:
        return loaded
    spec = importlib.util.spec_from_file_location(
        module_name, _DATA_TESTS / relative_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _validate_on_the_uk_local_area_fixture_s_day(
    dense_tests: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate on the day the UK local-area fixture was written for, with its
    incumbent target inventories, as that module's autouse fixture does."""

    contract = dense_tests.dc

    class FixtureDay(date):
        @classmethod
        def today(cls) -> FixtureDay:
            return cls(2026, 9, 7)

    monkeypatch.setattr(contract, "date", FixtureDay)
    rows = dense_tests._surface_rows()
    monkeypatch.setattr(
        contract,
        "_UK_DENSE_SURFACE_INVENTORIES",
        {
            grain: {
                "rows": len(rows[key]),
                "sha256": contract._canonical_sha256(
                    [
                        contract._uk_incumbent_row_identity(row, grain)
                        for row in rows[key]
                    ]
                ),
            }
            for grain, key in (("national", "national_rows"), ("local", "local_rows"))
        },
    )


def _refresh_ledger_line(folder: Path, name: str) -> None:
    """Give ``name`` its file's digest in the folder's ``sha256sums.txt``,
    where the folder has one and lists it, as the build's writer does."""

    ledger = folder / "sha256sums.txt"
    if not ledger.is_file():
        return
    lines = [
        f"{_sha256(folder / name)}  {name}" if line.endswith(f"  {name}") else line
        for line in ledger.read_text().splitlines()
    ]
    ledger.write_text("".join(f"{line}\n" for line in lines))


def _list_in_the_release_s_repository(folder: Path) -> None:
    """List every file in the release's own repository, where its build is
    published: the UK national fixture, adapted from the US one, lists some
    in the US repository, which verification refuses."""

    manifest_path = folder / "release_manifest.json"
    manifest = _json(manifest_path)
    repository = spec_for_release(manifest["release"]).hf_repo
    for entry in manifest["artifacts"].values():
        entry["repo_id"] = repository
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    _refresh_ledger_line(folder, "release_manifest.json")


def _write_the_files_it_only_lists(folder: Path, artifact_root: Path) -> None:
    """Write each file a national fixture lists but doesn't write (its
    dataset and calibration weights, under a digest of no file) into the
    artifact root, and record each file's real digest wherever its listed
    one stood, as the build that wrote it does. Verification reads every
    file the folder lists; the contract reads only their digests."""

    recorded_in = ("build_manifest.json", "release_certification.json")
    manifest = _json(folder / "release_manifest.json")
    replaced = {}
    for entry in manifest["artifacts"].values():
        name = entry["path"]
        if (folder / name).is_file() or (artifact_root / name).is_file():
            continue
        content = f"{name}, as its build wrote it".encode()
        (artifact_root / name).write_bytes(content)
        replaced[entry["sha256"]] = hashlib.sha256(content).hexdigest()
    for name in (*recorded_in, "release_manifest.json"):
        record = folder / name
        recorded = record.read_text()
        for listed, written in replaced.items():
            recorded = recorded.replace(listed, written)
        record.write_text(recorded)
    manifest_path = folder / "release_manifest.json"
    manifest = _json(manifest_path)
    for entry in manifest["artifacts"].values():
        if entry["path"] in recorded_in:
            entry["sha256"] = _sha256(folder / entry["path"])
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    for name in (*recorded_in, "release_manifest.json"):
        _refresh_ledger_line(folder, name)


def _contract_valid_folder(
    case: str, root: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """A build folder of ``RELEASES[case]`` that the release contract
    accepts, as its own tests build it, before verification."""

    national_tests = _contract_tests("engine_free/shared/test_contract.py")
    if case == "us_national":
        folder = national_tests._as_us_build_folder_release(
            national_tests._write_release_dir(root)
        )
        write_us_release_certification(folder)
        _write_the_files_it_only_lists(folder, root)
        return folder
    if case == "us_local":
        local_tests = _contract_tests("engine_free/shared/test_local_area_contract.py")
        return local_tests._write_local_bundle(root, release_id=RELEASES[case])
    if case == "uk_national":
        folder = national_tests._write_uk_national_release_dir(root)
        national_tests._write_uk_shared_record(folder)
        _list_in_the_release_s_repository(folder)
        _write_the_files_it_only_lists(folder, root)
        return folder
    dense_tests = _contract_tests("engine_free/uk/test_uk_dense_release_contract.py")
    _validate_on_the_uk_local_area_fixture_s_day(dense_tests, monkeypatch)
    return dense_tests.write_dense_bundle(root)


def _contract_failures(folder: Path) -> list[str]:
    try:
        validate_release_dir(folder)
    except ReleaseContractError as error:
        return list(error.failures)
    return []


@pytest.mark.parametrize("case", CASES)
def test_each_release_s_verified_folder_meets_the_release_contract(
    tmp_path, monkeypatch, case
):
    # The release contract's own fixture of the release, with the part files
    # its build wrote and the build manifest's record of them. Verification
    # adds the two files, which the contract then checks against the build.
    release = RELEASES[case]
    folder = _contract_valid_folder(case, tmp_path / "release", monkeypatch)
    checkout = verifying_checkout(tmp_path / "git")
    part_dir = tmp_path / "parts"
    part_dir.mkdir()
    part_files = []
    check_parts = {}
    for part in CHECK_PARTS[release]:
        document = part_document(release, part)
        part_file = part_dir / f"{part}.check_results.json"
        part_file.write_text(json.dumps(document, indent=2) + "\n")
        part_files.append(part_file)
        check_parts[part] = document["parts"][0]["run"]["policy_sha256"]
    build_manifest_path = folder / "build_manifest.json"
    build_manifest = _json(build_manifest_path)
    code = dict(build_manifest.get("code") or {})
    # The US local-area fixture's build records no commit before the release
    # ships the two files.
    code.setdefault("git_commit", checkout.on_main)
    code["check_parts"] = check_parts
    build_manifest_path.write_text(
        json.dumps({**build_manifest, "code": code}, indent=2) + "\n"
    )
    _refresh_ledger_line(folder, "build_manifest.json")
    hub = FakeHub(tmp_path / "hub")
    record = tmp_path / "hub" / "releases.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(releases_record(release, None)))
    hub.add(spec_for_release(release).hf_repo, "releases.json", record)
    monkeypatch.setattr(
        build_verification, "huggingface_download_function", lambda: hub.download
    )
    monkeypatch.setattr(build_verification, "default_checkout", lambda: checkout.path)

    exit_code = main(
        [
            str(folder),
            "--artifact-root",
            str(tmp_path / "release"),
            *(
                argument
                for part_file in part_files
                for argument in ("--part-results", str(part_file))
            ),
        ]
    )

    # With no current build to compare with, the promotion part fails, which
    # the contract doesn't read: upload takes a build whose own checks passed.
    assert exit_code == 1
    report = _json(folder / "verification_report.json")
    assert report["groups"]["build"]["verdict"] == "passed"
    assert report["groups"]["promotion"]["verdict"] == "failed"
    # Listed, the two files are what the contract checks the build's checks
    # by, in place of the older files.
    listed = {
        entry["path"]
        for entry in _json(folder / "release_manifest.json")["artifacts"].values()
    }
    assert set(WRITTEN) <= listed
    assert _contract_failures(folder) == []


# ---------------------------------------------------------------------------
# Belgium's two releases (3.1 · 16)
# ---------------------------------------------------------------------------

BE_CASES = sorted(BE_RELEASES)
BE_COMPARISON_ENTRY = "be_national_current_build_comparison"


def _be_folder(tmp_path: Path, case: str, **options: object) -> BuildFolder:
    """A BE build's folder. Its ``build`` part ran in the build's check node,
    which is not a release candidate's; its assembly's part is one's."""

    return write_build_folder(
        tmp_path, case, parts={"build": {"release_candidate": False}}, **options
    )


@pytest.mark.parametrize("case", BE_CASES)
def test_be_releases_are_verified(tmp_path, verify, case):
    folder = _be_folder(tmp_path, case)

    assert release_is_verified(folder.release_dir)
    assert verify(folder) == 0

    results = CheckResultsV1.model_validate(_results(folder))
    report = VerificationReportV1.model_validate(_report(folder))
    assert [part.part for part in results.parts] == [
        "build",
        "national_release",
        "national_promotion",
    ]
    assert (report.country, report.release) == ("be", BE_RELEASES[case])
    assert report.verdict == "passed"
    # The assembly's part, not the check node's, says whether the build is a
    # release candidate.
    assert report.release_candidate is True
    assert _outcomes(_results(folder), "national_promotion").keys() == {
        "be_national_build_commit_on_main",
        BE_COMPARISON_ENTRY,
    }


@pytest.mark.parametrize(
    ("error", "exit_code", "status"),
    [(PASSING_ERROR, 0, "passed"), (FAILING_ERROR, 1, "failed")],
    ids=["lower loss", "higher loss"],
)
@pytest.mark.parametrize("case", BE_CASES)
def test_a_be_build_is_compared_with_its_current_build(
    tmp_path, verify, case, error, exit_code, status
):
    """The dataset registry has no entry for a BE release, so the current
    build is read from ``releases.json`` in the repository the release
    contract names."""

    folder = _be_folder(tmp_path, case, error=error)

    assert verify(folder) == exit_code

    outcome = _outcomes(_results(folder), "national_promotion")[BE_COMPARISON_ENTRY]
    assert outcome["status"] == status
    assert outcome["details"]["current_build"] == CURRENT_BUILD
    assert outcome["details"]["compared_share"]["share"] == 1.0
    # The current build may change between two verifications, so the record
    # is never read from a copy an earlier read left on the machine.
    record_reads = [
        cache_dir
        for filename, cache_dir in folder.hub.cache_dirs
        if filename == "releases.json"
    ]
    assert record_reads and all(cache_dir is not None for cache_dir in record_reads)


def test_a_be_current_build_from_the_earlier_builder_is_evidence_absent(
    tmp_path, verify
):
    """The earlier builder wrote no schema 9 diagnostics, whose rows name
    their target and geography; such a build can't be compared with."""

    folder = _be_folder(tmp_path, "be_2025")
    current_folder = f"releases/{folder.release}/{CURRENT_BUILD}"
    repository = release_repository(folder.release)
    diagnostics = folder.hub.files[
        (repository, f"{current_folder}/calibration_diagnostics.json")
    ]
    diagnostics.write_text(json.dumps({"schema_version": 6, "targets": []}))
    manifest_path = folder.hub.files[
        (repository, f"{current_folder}/release_manifest.json")
    ]
    manifest = _json(manifest_path)
    manifest["artifacts"]["calibration_diagnostics"]["sha256"] = _sha256(diagnostics)
    manifest_path.write_text(json.dumps(manifest))

    assert verify(folder) == 1

    outcome = _outcomes(_results(folder), "national_promotion")[BE_COMPARISON_ENTRY]
    assert outcome["status"] == "evidence_absent"
    assert outcome["blocking"] is True
    report = _report(folder)
    assert report["groups"]["build"]["verdict"] == "passed"
    assert report["groups"]["promotion"]["blocking"] == [BE_COMPARISON_ENTRY]


@pytest.mark.parametrize(
    ("problem", "expected"),
    [
        ("no_repository_record", "holds no releases.json"),
        ("no_current_build", "names no current build"),
        ("record_unreadable", "releases.json of microcosm-be-2026-national could not"),
        ("no_repository", "releases.json of microcosm-be-2026-national could not"),
        ("missing_file", "calibration_diagnostics.json"),
    ],
)
def test_a_be_build_with_no_readable_current_build_is_evidence_absent(
    tmp_path, verify, problem, expected
):
    folder = _be_folder(tmp_path, "be_2026", current=problem != "no_current_build")
    repository = release_repository(folder.release)
    if problem == "no_repository_record":
        folder.hub.remove(repository, "releases.json")
    elif problem == "record_unreadable":
        folder.hub.cached["releases.json"] = folder.hub.files[
            (repository, "releases.json")
        ]
        folder.hub.fail["releases.json"] = hub_unreachable(repository, "releases.json")
    elif problem == "no_repository":
        folder.hub.fail["releases.json"] = repository_missing(
            repository, "releases.json"
        )
    elif problem == "missing_file":
        folder.hub.remove(
            repository,
            f"releases/{folder.release}/{CURRENT_BUILD}/calibration_diagnostics.json",
        )

    assert verify(folder) == 1

    outcome = _outcomes(_results(folder), "national_promotion")[BE_COMPARISON_ENTRY]
    assert outcome["status"] == "evidence_absent"
    assert expected in outcome["reason"]


def test_a_be_build_off_main_fails_promotion(tmp_path, verify):
    folder = _be_folder(tmp_path, "be_2026", on_main=False)

    assert verify(folder) == 1

    outcome = _outcomes(_results(folder), "national_promotion")[
        "be_national_build_commit_on_main"
    ]
    assert outcome["status"] == "failed"
    assert folder.commit in outcome["failures"][0]


def test_be_declares_its_promotion_stages_as_the_other_countries_do():
    """Provenance, then the comparison. BE has no certification record, so
    no entry asks which reference build one compared with."""

    from microcosm.build.country_spec import load_gates_manifest

    gates = load_gates_manifest("be")
    stages = [
        stage for stage in gates.phases if stage.startswith("national_promotion.")
    ]
    assert stages == [
        "national_promotion.provenance",
        "national_promotion.current_build",
    ]
    assert {gates.group_of(stage) for stage in stages} == {"promotion"}
    declared = {
        entry.id: (entry.phase, entry.criticality, entry.evidence_absent_blocks)
        for entry in gates.gates
        if entry.phase in {*stages, "national_release.final"}
    }
    assert declared == {
        "be_national_source_coverage": (
            "national_release.final",
            "release_blocking",
            True,
        ),
        "be_national_build_commit_on_main": (stages[0], "release_blocking", True),
        BE_COMPARISON_ENTRY: (stages[1], "release_blocking", True),
    }


# ---------------------------------------------------------------------------
# What a driver gave verification (review of tracker task 3.1 · 6)
# ---------------------------------------------------------------------------


def _given_folder(tmp_path: Path) -> tuple[Path, list[Path]]:
    """A release folder with a report, and two part files."""

    release_dir = tmp_path / "release"
    release_dir.mkdir()
    (release_dir / build_verification.VERIFICATION_REPORT_FILE).write_text(
        '{"verdict": "passed"}'
    )
    parts = [tmp_path / "base.check_results.json", tmp_path / "release.json"]
    for part in parts:
        part.write_text(json.dumps({"part": part.stem}))
    return release_dir, parts


def test_a_record_of_the_same_verification_has_no_change(tmp_path):
    """A driver records what it gave verification once the report is
    written; the same part files, checks modes and report give no change."""

    release_dir, parts = _given_folder(tmp_path)
    recorded = build_verification.verification_record(
        release_dir, part_results=parts, checks=["promotion=enforce"]
    )
    assert recorded["report_sha256"] == _sha256(
        release_dir / build_verification.VERIFICATION_REPORT_FILE
    )
    assert recorded["given"]["checks"] == {"build": None, "promotion": "enforce"}
    assert recorded["given"]["part_results"] == {
        str(part): _sha256(part) for part in parts
    }
    # The checks are compared by the modes they name: none names promotion
    # enforce too.
    current = build_verification.verification_record(
        release_dir, part_results=parts, checks=[]
    )
    assert build_verification.verification_record_change(recorded, current) is None


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("promotion", "promotion checks: enforce when verified, skip now"),
        ("build", "build checks: none named when verified, report now"),
        ("added", "added.json: given now, not when verified"),
        ("removed", "release.json: given when verified, not now"),
        ("changed", "release.json: changed since it was verified"),
        ("report", "is not the report this run's verification wrote"),
        ("no report", "holds no verification report"),
    ],
)
def test_each_change_since_verification_is_named(tmp_path, change, expected):
    """A resumed run verifies the folder again when its checks modes, a part
    file it gives, or the folder's report changed since verification ran,
    and says which."""

    release_dir, parts = _given_folder(tmp_path)
    recorded = build_verification.verification_record(
        release_dir, part_results=parts, checks=["promotion=enforce"]
    )
    checks = ["promotion=enforce"]
    report = release_dir / build_verification.VERIFICATION_REPORT_FILE
    if change == "promotion":
        checks = ["promotion=skip"]
    elif change == "build":
        checks = ["build=report", "promotion=enforce"]
    elif change == "added":
        added = tmp_path / "added.json"
        added.write_text("{}")
        parts = [*parts, added]
    elif change == "removed":
        parts = parts[:1]
    elif change == "changed":
        parts[1].write_text('{"part": "release", "outcome": "failed"}')
    elif change == "report":
        report.write_text('{"verdict": "failed"}')
    else:
        report.unlink()

    current = build_verification.verification_record(
        release_dir, part_results=parts, checks=checks
    )
    reason = build_verification.verification_record_change(recorded, current)
    assert reason is not None and expected in reason


def test_no_record_is_a_change(tmp_path):
    """A verification with no record of what it was given (one an earlier
    commit ran, or one whose driver stopped before recording it) is run
    again."""

    release_dir, parts = _given_folder(tmp_path)
    current = build_verification.verification_record(
        release_dir, part_results=parts, checks=[]
    )
    for recorded in (None, {}, {"given": "x"}):
        reason = build_verification.verification_record_change(recorded, current)
        assert reason is not None
        assert "no record of what verification was given" in reason
