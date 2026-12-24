"""The build verification command, ``microcosm-verify-release-build`` (3.1 · 1).

It turns a build folder of one of the four verified releases into
``check_results.json`` (every build part as its own file recorded it, then
the promotion part it runs) and ``verification_report.json``, lists both in
the folder's ``release_manifest.json`` and refreshes its checksum ledger.
Exit 0 when the report passes, 1 when it fails (both files written), 2 when
it refuses (nothing written).

Every test verifies a folder from ``verification_folders``: a stored build
of the release, its part files, a checkout whose bare ``origin`` holds the
build's commit, and a fake Hub with the release's current build. Nothing
reaches the network.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from microcosm.build import build_verification
from microcosm.build.build_verification import (
    CheckGroupModes,
    main,
    parse_check_group_modes,
    release_is_verified,
)
from microcosm.data.registry import spec_for_release
from microcosm.diagnostics import CheckResultsV1, VerificationReportV1
from test_support.microcosm_build.verification_folders import (
    CHECK_PARTS,
    CURRENT_BUILD,
    FAILING_ERROR,
    RELEASES,
    BuildFolder,
    part_document,
    write_build_folder,
)
from test_support.microcosm_data.hub_errors import hub_unreachable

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


@pytest.mark.parametrize(
    "release",
    [
        "microcosm-us-2024-evidence",
        "microcosm-us-2024-receipt-donor",
        "microcosm-us-2024-annual",
        "microcosm-be-2025-national",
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
