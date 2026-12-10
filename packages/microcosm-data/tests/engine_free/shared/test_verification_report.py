"""The verification report: each check group's mode and verdict, and every
check's result (tracker task 7b · 10)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from microcosm.data.verification_report import (
    CHECK_GROUPS,
    VERIFICATION_REPORT_FIELDS,
    VerificationReportError,
    combined_status,
    compose_verification_report,
    group_verdict,
    parse_checks_modes,
    verification_report_shape_failures,
    verified_for_release,
)

_DIGEST = "a" * 64
_COMMIT = "b" * 40
_ENFORCED = {"build": "enforce", "promotion": "enforce"}


def _result(
    status: str,
    *,
    criticality: str = "release_blocking",
    statuses: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "group": "build",
        "phase": "terminal",
        "criticality": criticality,
        "status": status,
        "statuses": {"release_cut": status} if statuses is None else statuses,
    }


def _uk_part(**changes: Any) -> dict[str, Any]:
    part: dict[str, Any] = {
        "candidate_name": "microcosm_uk_2024_25",
        "parent_spine": {"sha256": _DIGEST},
        "since_baseline": {"baseline": "microcosm-uk-2024-25-national@a"},
        "parts": {"release_cut": {"statuses": {"passed": 1}}},
        "spec": {},
        "doctrine": {},
        "diagnostics_sha256": _DIGEST,
        "score_evaluation": {},
        "exclusions_evaluated_on": "2026-12-01",
    }
    part.update(changes)
    return part


def _compose(**changes: Any) -> dict[str, Any]:
    """A UK report whose blocking check passed and whose diagnostic check
    failed, run in enforce mode, unless ``changes`` say otherwise."""

    arguments: dict[str, Any] = {
        "country": "uk",
        "release": "microcosm-uk-2024-25-national",
        "build": "uk-frs-calibration-attempt-20261201T090000Z-0a1b2c3d",
        "modes": _ENFORCED,
        "results": {
            "uk_target_fit": _result("passed"),
            "uk_high_value_homes_support": _result("failed", criticality="diagnostic"),
        },
        "dataset": {
            "filename": "microcosm_uk_2024_25.h5",
            "sha256": _DIGEST,
            "size_bytes": 10,
        },
        "check_file": {
            "filename": "checks.json",
            "sha256": _DIGEST,
            "gates_manifest_sha256": _DIGEST,
            "policy_sha256": _DIGEST,
        },
        "code": {
            "repository": "PolicyEngine/microcosm",
            "git_commit": _COMMIT,
            "git_dirty": False,
        },
        "build_commit": _COMMIT,
        "changed_since_build": [],
        "build_record": {"sha256": _DIGEST},
        "checks": {
            "release_cut": {"filename": "release_cut_gates.json", "sha256": _DIGEST}
        },
        "reform_validation": {"filename": "reform_validation.json", "sha256": _DIGEST},
        "comparison": {
            "reference": {"release": "microcosm-uk-2024-25-national", "build": "a"},
            "report": {"filename": "score_vs_reference.json", "sha256": _DIGEST},
        },
        "uk": _uk_part(),
    }
    arguments.update(changes)
    return compose_verification_report(**arguments)


@pytest.mark.parametrize(
    ("values", "modes"),
    [
        pytest.param([], _ENFORCED, id="default"),
        pytest.param(["report"], {"build": "report", "promotion": "report"}, id="both"),
        pytest.param(
            ["build=skip"], {"build": "skip", "promotion": "enforce"}, id="one"
        ),
        pytest.param(
            ["promotion=report", "build=skip"],
            {"build": "skip", "promotion": "report"},
            id="each",
        ),
    ],
)
def test_checks_values_give_each_group_one_mode(values, modes) -> None:
    assert parse_checks_modes(values) == modes


@pytest.mark.parametrize(
    ("values", "named"),
    [
        pytest.param(["build=report", "build=skip"], "sets the build group again"),
        pytest.param(["skip", "promotion=report"], "sets the promotion group again"),
        pytest.param(["report", "skip"], "sets the build group again"),
        pytest.param(["release=report"], "the group must be one of"),
        pytest.param(["lenient"], "the mode must be one of"),
        pytest.param(["build=lenient"], "the mode must be one of"),
    ],
)
def test_checks_values_that_set_a_group_twice_or_name_no_mode_are_refused(
    values, named
) -> None:
    with pytest.raises(VerificationReportError) as refused:
        parse_checks_modes(values)
    assert any(named in failure for failure in refused.value.failures)


@pytest.mark.parametrize(
    ("statuses", "combined"),
    [
        (["passed", "passed"], "passed"),
        (["passed", "not_applicable"], "not_applicable"),
        (["passed", "unreached"], "unreached"),
        (["evidence_absent", "passed"], "evidence_absent"),
        (["failed", "unreached"], "failed"),
    ],
)
def test_a_check_two_reports_ran_takes_the_worse_status(statuses, combined) -> None:
    assert combined_status(statuses) == combined


def test_a_combined_status_needs_a_known_status() -> None:
    with pytest.raises(ValueError, match="at least one status"):
        combined_status([])
    with pytest.raises(ValueError, match="unknown check statuses"):
        combined_status(["passed", "green"])


@pytest.mark.parametrize(
    ("mode", "results", "verdict"),
    [
        pytest.param("skip", [_result("failed")], "skipped", id="skip"),
        pytest.param("enforce", [], "no_checks", id="no-checks"),
        pytest.param("enforce", [_result("passed")], "passed", id="passed"),
        pytest.param(
            "report", [_result("not_applicable")], "passed", id="not-applicable"
        ),
        pytest.param("enforce", [_result("failed")], "failed", id="failed"),
        pytest.param("report", [_result("unreached")], "failed", id="unreached"),
        pytest.param(
            "enforce", [_result("evidence_absent")], "failed", id="evidence-absent"
        ),
        pytest.param(
            "enforce",
            [_result("passed"), _result("failed", criticality="diagnostic")],
            "passed",
            id="failed-diagnostic",
        ),
    ],
)
def test_a_group_fails_only_on_a_blocking_check_that_did_not_pass(
    mode, results, verdict
) -> None:
    assert group_verdict(mode, results) == verdict


def test_the_report_records_each_group_s_mode_and_verdict_and_every_result() -> None:
    report = _compose()

    assert list(report) == [*VERIFICATION_REPORT_FIELDS, "uk"]
    assert report["kind"] == "microcosm_verification_report"
    assert report["groups"] == {
        "build": {"mode": "enforce", "verdict": "passed"},
        "promotion": {"mode": "enforce", "verdict": "no_checks"},
    }
    assert report["results"]["uk_high_value_homes_support"]["status"] == "failed"
    assert verified_for_release(report)
    assert verification_report_shape_failures(json.loads(json.dumps(report))) == []


@pytest.mark.parametrize(
    ("modes", "results", "build_group"),
    [
        pytest.param(
            {"build": "report", "promotion": "report"},
            {"uk_target_fit": _result("passed")},
            {"mode": "report", "verdict": "passed"},
            id="report-mode",
        ),
        pytest.param(
            _ENFORCED,
            {"uk_target_fit": _result("failed")},
            {"mode": "enforce", "verdict": "failed"},
            id="failed",
        ),
        pytest.param(
            {"build": "skip", "promotion": "enforce"},
            {"uk_target_fit": _result("skipped", statuses={})},
            {"mode": "skip", "verdict": "skipped"},
            id="skipped",
        ),
    ],
)
def test_only_every_group_enforced_with_none_failed_is_verified_for_release(
    modes, results, build_group
) -> None:
    skipped = modes["build"] == "skip"
    passed = build_group["verdict"] == "passed"
    report = _compose(
        modes=modes,
        results=results,
        uk=_uk_part(
            parts={} if skipped else {"release_cut": {}},
            since_baseline={"baseline": "a"} if passed else None,
        ),
    )

    assert report["groups"]["build"] == build_group
    assert not verified_for_release(report)


def test_verified_for_release_reads_only_a_verification_report() -> None:
    report = _compose()
    assert not verified_for_release(
        {**report, "kind": "microcosm_release_certification"}
    )
    assert not verified_for_release(
        {**report, "groups": {"build": report["groups"]["build"]}}
    )
    assert not verified_for_release(None)


def test_a_verdict_that_its_results_do_not_give_is_refused() -> None:
    report = _compose(
        results={"uk_target_fit": _result("failed")}, uk=_uk_part(since_baseline=None)
    )
    report["groups"]["build"]["verdict"] = "passed"

    failures = verification_report_shape_failures(report)

    assert any(
        "groups.build.verdict must be 'failed'" in failure for failure in failures
    )


def test_a_skipped_check_outside_a_skipped_group_is_refused() -> None:
    with pytest.raises(VerificationReportError, match="every check of a skipped"):
        _compose(results={"uk_target_fit": _result("skipped", statuses={})})


def test_a_skipped_group_s_checks_must_all_be_skipped_and_in_no_report() -> None:
    with pytest.raises(VerificationReportError, match="every check of a skipped"):
        _compose(
            modes={"build": "skip", "promotion": "enforce"},
            results={"uk_target_fit": _result("passed")},
            uk=_uk_part(parts={}, since_baseline=None),
        )
    with pytest.raises(VerificationReportError, match="statuses must be empty"):
        _compose(
            modes={"build": "skip", "promotion": "enforce"},
            results={
                "uk_target_fit": _result("skipped", statuses={"release_cut": "passed"})
            },
            uk=_uk_part(parts={}, since_baseline=None),
        )
    with pytest.raises(VerificationReportError, match="uk.parts must be empty"):
        _compose(
            modes={"build": "skip", "promotion": "enforce"},
            results={"uk_target_fit": _result("skipped", statuses={})},
        )


def test_a_check_s_status_must_be_the_worse_its_reports_recorded() -> None:
    with pytest.raises(VerificationReportError, match="worse of the statuses"):
        _compose(
            results={
                "uk_target_fit": _result(
                    "passed", statuses={"spine": "passed", "release_cut": "failed"}
                )
            }
        )


def test_a_failed_build_may_carry_no_record_since_the_baseline() -> None:
    """The release cut records the change since the baseline only when its
    checks reached it, so a failed build group may carry none; a passed one
    must."""
    failed = _compose(
        results={"uk_target_fit": _result("failed")},
        uk=_uk_part(since_baseline=None),
    )
    assert failed["uk"]["since_baseline"] is None
    with pytest.raises(
        VerificationReportError, match="since_baseline must be an object"
    ):
        _compose(uk=_uk_part(since_baseline=None))


def test_a_report_from_a_dirty_checkout_is_refused() -> None:
    with pytest.raises(VerificationReportError, match="git_dirty must be false"):
        _compose(
            code={
                "repository": "PolicyEngine/microcosm",
                "git_commit": _COMMIT,
                "git_dirty": True,
            }
        )


def test_the_groups_are_the_check_file_s() -> None:
    assert CHECK_GROUPS == ("build", "promotion")
