"""The record a verified build ships: ``verification_report.json``.

The verification command, ``tools/verify_build.py``, writes one report of
this kind for each UK national build it verifies (tracker task 7b · 10), in
place of the ``release_certification.json`` record of
:mod:`microcosm.data.release_certification`, which US builds keep writing
until they move to this report too (tracker task 7b · 11). The release
contract and the UK reference lookup still read the older record of builds
certified before this report existed.

The report names the release and the build, the dataset it verified (its
file name, SHA-256 and size), the check file whose checks ran (``gates.json``
by the SHA-256 of its bytes, with the digests of its entries the check
reports carry), the commit that verified the build and the commit that
built it, the build record by the SHA-256 of its bytes, each check report by
file name and SHA-256, the reform validation, the comparison with the
reference build, and the overrides of the build's checks it was given. Then
the checks themselves:

- ``groups`` gives each check group (:data:`CHECK_GROUPS`) the mode it ran
  under (:data:`CHECKS_MODES`, set with ``--checks``) and its verdict
  (:data:`GROUP_VERDICTS`), which :func:`group_verdict` computes from the
  group's results.
- ``results`` gives each check in the check file its group, phase, blocking
  setting (``criticality``), its status, and the status each check report
  recorded for it, keyed by the report's name; a check two reports ran (the
  UK's ``uk_aggregate_admin``) takes the worse of the two
  (:func:`combined_status`). Every check of a skipped group is ``skipped``,
  and no other check is.

The report carries no overall verdict: a build may be published only when
every group ran in ``enforce`` mode and none failed
(:func:`verified_for_release`). It ends with the country's own part, ``uk``.

:func:`compose_verification_report` builds a report and refuses a malformed
one. :func:`verification_report_shape_failures` is the check it uses, which
the release contract runs before it binds a report to the release folder and
its manifests. Like :mod:`microcosm.data.release_certification`, this module
imports nothing else from the package, so the contract and the build package
can both import it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from typing import Any

__all__ = [
    "CHECKS_MODES",
    "CHECK_GROUPS",
    "CHECK_STATUSES",
    "GROUP_VERDICTS",
    "PASSING_STATUSES",
    "VERIFICATION_REPORT_ARTIFACT_KEY",
    "VERIFICATION_REPORT_ARTIFACT_KIND",
    "VERIFICATION_REPORT_COUNTRY_PART_FIELDS",
    "VERIFICATION_REPORT_FIELDS",
    "VERIFICATION_REPORT_FILENAME",
    "VERIFICATION_REPORT_KIND",
    "VERIFICATION_REPORT_OVERRIDES",
    "VERIFICATION_REPORT_SCHEMA_VERSION",
    "VerificationReportError",
    "combined_status",
    "compose_verification_report",
    "group_verdict",
    "parse_checks_modes",
    "verification_report_shape_failures",
    "verified_for_release",
]

VERIFICATION_REPORT_FILENAME = "verification_report.json"
VERIFICATION_REPORT_KIND = "microcosm_verification_report"
VERIFICATION_REPORT_SCHEMA_VERSION = 1
#: The release manifest lists the report under this key, with this artifact
#: kind (the kind the UK assembler gives every evidence file).
VERIFICATION_REPORT_ARTIFACT_KEY = "verification_report"
VERIFICATION_REPORT_ARTIFACT_KIND = "diagnostics"
#: The groups a check file puts each check in (``group`` in ``gates.json``):
#: the checks run before a build may be published, and the checks run before
#: a published build becomes its release's current build. Every check is in
#: the build group until promotion checks are written.
CHECK_GROUPS = ("build", "promotion")
#: How a group's checks run (``--checks``): ``enforce`` runs them and stops
#: the build on a failed blocking check, ``report`` runs them and records
#: every result without stopping, and ``skip`` runs none of them.
CHECKS_MODES = ("enforce", "report", "skip")
#: A group's verdict: ``passed`` when no blocking check failed, ``failed``
#: when one did, ``skipped`` under ``skip``, and ``no_checks`` for a group
#: the check file gives no check.
GROUP_VERDICTS = ("passed", "failed", "skipped", "no_checks")
#: A check's status: the check runner's outcomes, from best to worst, and
#: ``skipped`` for a check of a skipped group.
CHECK_STATUSES = (
    "passed",
    "not_applicable",
    "unreached",
    "evidence_absent",
    "failed",
    "skipped",
)
#: The statuses of a blocking check that let its group pass: the check
#: runner's shippable statuses (``_SHIPPABLE_STATUSES`` in
#: ``microcosm.build.gate_battery``).
#: The statuses that let a blocking check's group pass.
PASSING_STATUSES = frozenset({"passed", "not_applicable"})
_CRITICALITIES = ("release_blocking", "diagnostic")
#: Every report's fields, in the order the report carries them, before its
#: country part.
VERIFICATION_REPORT_FIELDS = (
    "schema_version",
    "kind",
    "country",
    "release",
    "build",
    "tier",
    "groups",
    "dataset",
    "check_file",
    "code",
    "build_commit",
    "changed_since_build",
    "build_record",
    "checks",
    "results",
    "reform_validation",
    "comparison",
    "overrides",
)
#: The overrides of a build's checks each country's verification takes, in
#: the order the build manifest's ``build_checks`` record lists them
#: (``ALLOW_MISSING_STAGING`` in :mod:`microcosm.data.build_checks`).
VERIFICATION_REPORT_OVERRIDES: Mapping[str, tuple[str, ...]] = {
    "uk": ("--allow-missing-staging",),
}
#: Each country's part, the report's last field, and that part's fields: the
#: UK part of ``release_certification.json``
#: (``RELEASE_CERTIFICATION_COUNTRY_PART_FIELDS``). ``parts`` summarises
#: each check report the report read, and is empty, with ``since_baseline``
#: null, when the build group was skipped and no report was read.
VERIFICATION_REPORT_COUNTRY_PART_FIELDS: Mapping[str, tuple[str, ...]] = {
    "uk": (
        "candidate_name",
        "parent_spine",
        "since_baseline",
        "parts",
        "spec",
        "doctrine",
        "diagnostics_sha256",
        "score_evaluation",
        "exclusions_evaluated_on",
    ),
}
_GROUP_FIELDS = ("mode", "verdict")
_RESULT_FIELDS = ("group", "phase", "criticality", "status", "statuses")
_DATASET_FIELDS = ("filename", "sha256", "size_bytes")
_CHECK_FILE_FIELDS = ("filename", "sha256", "gates_manifest_sha256", "policy_sha256")
_CODE_FIELDS = ("repository", "git_commit", "git_dirty")
_FILE_FIELDS = ("filename", "sha256")
_COMPARISON_FIELDS = ("reference", "report")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
#: A build ID: the name of the build's folder in its release.
_BUILD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_FILE = VERIFICATION_REPORT_FILENAME


class VerificationReportError(ValueError):
    """A ``--checks`` value is refused, or a composed report is malformed.

    Attributes:
        failures: Every refusal, each a sentence naming what it refuses.
    """

    def __init__(self, failures: Iterable[str]) -> None:
        self.failures = list(failures)
        listed = "\n".join(f"  - {failure}" for failure in self.failures)
        super().__init__(f"{_FILE} is refused:\n{listed}")


def parse_checks_modes(values: Sequence[str]) -> dict[str, str]:
    """Each check group's mode, from the values of ``--checks``.

    A bare mode (``enforce``, ``report`` or ``skip``) sets every group; a
    ``<group>=<mode>`` value sets one group. A group no value sets runs in
    ``enforce`` mode. A group set twice, whether by two values naming it or
    by a bare mode and a value naming it, is refused, as are an unknown
    group and an unknown mode.

    Raises:
        VerificationReportError: Naming every refused value.
    """

    modes: dict[str, str] = {}
    failures: list[str] = []
    for value in values:
        group_name, separator, mode = str(value).rpartition("=")
        groups = (group_name,) if separator else CHECK_GROUPS
        if separator and group_name not in CHECK_GROUPS:
            failures.append(
                f"--checks {value}: the group must be one of {list(CHECK_GROUPS)}, "
                f"got {group_name!r}."
            )
            continue
        if mode not in CHECKS_MODES:
            failures.append(
                f"--checks {value}: the mode must be one of {list(CHECKS_MODES)}, "
                f"got {mode!r}."
            )
            continue
        for group in groups:
            if group in modes:
                failures.append(
                    f"--checks {value} sets the {group} group again: each group "
                    "takes one mode, from one value."
                )
            else:
                modes[group] = mode
    if failures:
        raise VerificationReportError(failures)
    return {group: modes.get(group, "enforce") for group in CHECK_GROUPS}


def combined_status(statuses: Iterable[str]) -> str:
    """The worse of the statuses check reports recorded for one check, in
    :data:`CHECK_STATUSES` order (``failed`` is worst)."""

    order = {status: rank for rank, status in enumerate(CHECK_STATUSES)}
    recorded = [str(status) for status in statuses]
    if not recorded:
        raise ValueError("a check's combined status needs at least one status.")
    unknown = sorted(set(recorded) - set(order))
    if unknown:
        raise ValueError(f"unknown check statuses {unknown}.")
    return max(recorded, key=order.__getitem__)


def group_verdict(mode: str, results: Iterable[Mapping[str, Any]]) -> str:
    """A group's verdict from its mode and its checks' results.

    ``skipped`` under ``skip``; ``no_checks`` when the group has no check;
    otherwise ``passed`` when every blocking check (``criticality``
    ``release_blocking``) passed or does not apply, and ``failed`` when one
    did not. Diagnostic checks never fail a group.
    """

    if mode == "skip":
        return "skipped"
    results = list(results)
    if not results:
        return "no_checks"
    for result in results:
        if (
            result.get("criticality") == "release_blocking"
            and result.get("status") not in PASSING_STATUSES
        ):
            return "failed"
    return "passed"


def verified_for_release(report: object) -> bool:
    """Whether ``report`` lets its build be published: every group ran in
    ``enforce`` mode, and none failed (``passed`` or ``no_checks``)."""

    if (
        not isinstance(report, Mapping)
        or report.get("kind") != VERIFICATION_REPORT_KIND
    ):
        return False
    groups = report.get("groups")
    if not isinstance(groups, Mapping) or set(groups) != set(CHECK_GROUPS):
        return False
    return all(
        isinstance(group, Mapping)
        and group.get("mode") == "enforce"
        and group.get("verdict") in ("passed", "no_checks")
        for group in groups.values()
    )


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def _is_git_commit(value: object) -> bool:
    return isinstance(value, str) and _GIT_COMMIT_RE.fullmatch(value) is not None


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _is_bare_file_name(value: object) -> bool:
    return (
        _is_text(value) and value not in {".", ".."} and not set(value) & {"/", "\\"}  # type: ignore[arg-type]
    )


def _has_fields(value: object, fields: Iterable[str]) -> bool:
    return isinstance(value, Mapping) and set(value) == set(fields)


def _file_reference_failures(value: object, field: str) -> list[str]:
    if (
        _has_fields(value, _FILE_FIELDS)
        and _is_bare_file_name(value["filename"])  # type: ignore[index]
        and _is_sha256(value["sha256"])  # type: ignore[index]
    ):
        return []
    return [
        f"{_FILE} {field} must carry exactly 'filename', a bare file name, and "
        "'sha256', its SHA-256 hex digest."
    ]


def _results_failures(results: object, groups: object) -> list[str]:
    """The results' shape, and each group's verdict recomputed from them."""

    if not isinstance(results, Mapping) or not results:
        return [f"{_FILE} results must be an object of every check's result."]
    failures: list[str] = []
    by_group: dict[str, list[Mapping[str, Any]]] = {group: [] for group in CHECK_GROUPS}
    for check_id, result in results.items():
        field = f"results.{check_id}"
        if not _is_text(check_id) or not _has_fields(result, _RESULT_FIELDS):
            failures.append(
                f"{_FILE} {field} must carry exactly {list(_RESULT_FIELDS)}."
            )
            continue
        if result["group"] not in CHECK_GROUPS:
            failures.append(
                f"{_FILE} {field}.group must be one of {list(CHECK_GROUPS)}, got "
                f"{result['group']!r}."
            )
            continue
        if not _is_text(result["phase"]):
            failures.append(f"{_FILE} {field}.phase must be the check's phase.")
        if result["criticality"] not in _CRITICALITIES:
            failures.append(
                f"{_FILE} {field}.criticality must be one of {list(_CRITICALITIES)}, "
                f"got {result['criticality']!r}."
            )
        statuses = result["statuses"]
        mode = (
            groups.get(result["group"], {}).get("mode")
            if isinstance(groups, Mapping)
            and isinstance(groups.get(result["group"]), Mapping)
            else None
        )
        if result["status"] not in CHECK_STATUSES:
            failures.append(
                f"{_FILE} {field}.status must be one of {list(CHECK_STATUSES)}, got "
                f"{result['status']!r}."
            )
        elif (result["status"] == "skipped") != (mode == "skip"):
            failures.append(
                f"{_FILE} {field}.status is {result['status']!r} in a group run in "
                f"{mode!r} mode: every check of a skipped group is 'skipped', and "
                "no other check is."
            )
        if not isinstance(statuses, Mapping) or not all(
            _is_text(name) and status in CHECK_STATUSES[:-1]
            for name, status in statuses.items()
        ):
            failures.append(
                f"{_FILE} {field}.statuses must map each check report's name to "
                "the status it recorded."
            )
        elif mode == "skip" and statuses:
            failures.append(
                f"{_FILE} {field}.statuses must be empty: a skipped check is in "
                "no report."
            )
        elif (
            mode != "skip"
            and result["status"] in CHECK_STATUSES
            and (not statuses or combined_status(statuses.values()) != result["status"])
        ):
            failures.append(
                f"{_FILE} {field}.status must be the worse of the statuses its "
                "check reports recorded."
            )
        by_group[result["group"]].append(result)
    if failures or not isinstance(groups, Mapping):
        return failures
    for group, members in by_group.items():
        recorded = groups.get(group)
        if not isinstance(recorded, Mapping):
            continue
        expected = group_verdict(str(recorded.get("mode")), members)
        if recorded.get("verdict") != expected:
            failures.append(
                f"{_FILE} groups.{group}.verdict must be {expected!r}, the verdict "
                f"its checks' results give, got {recorded.get('verdict')!r}."
            )
    return failures


def _groups_failures(groups: object) -> list[str]:
    if not isinstance(groups, Mapping) or list(groups) != list(CHECK_GROUPS):
        return [
            f"{_FILE} groups must give each of {list(CHECK_GROUPS)}, in that "
            "order, its mode and verdict."
        ]
    failures = []
    for group, entry in groups.items():
        if not (
            _has_fields(entry, _GROUP_FIELDS)
            and entry["mode"] in CHECKS_MODES
            and entry["verdict"] in GROUP_VERDICTS
        ):
            failures.append(
                f"{_FILE} groups.{group} must carry exactly 'mode', one of "
                f"{list(CHECKS_MODES)}, and 'verdict', one of {list(GROUP_VERDICTS)}."
            )
    return failures


def _uk_part_failures(
    part: object, *, build_mode: object, build_verdict: object
) -> list[str]:
    fields = VERIFICATION_REPORT_COUNTRY_PART_FIELDS["uk"]
    if not _has_fields(part, fields):
        return [f"{_FILE} uk must carry exactly {list(fields)}."]
    failures = []
    if not _is_text(part["candidate_name"]):  # type: ignore[index]
        failures.append(f"{_FILE} uk.candidate_name must be a non-empty string.")
    for field in ("parent_spine", "parts", "spec", "doctrine", "score_evaluation"):
        if not isinstance(part[field], Mapping):  # type: ignore[index]
            failures.append(f"{_FILE} uk.{field} must be an object.")
    since_baseline = part["since_baseline"]  # type: ignore[index]
    if build_mode == "skip":
        if part["parts"] or since_baseline is not None:  # type: ignore[index]
            failures.append(
                f"{_FILE} uk.parts must be empty and uk.since_baseline null when "
                "the build group was skipped: no check report was read."
            )
    elif build_verdict == "passed" and not isinstance(since_baseline, Mapping):
        failures.append(
            f"{_FILE} uk.since_baseline must be an object when the build group passed."
        )
    elif since_baseline is not None and not isinstance(since_baseline, Mapping):
        failures.append(f"{_FILE} uk.since_baseline must be an object or null.")
    if not _is_sha256(part["diagnostics_sha256"]):  # type: ignore[index]
        failures.append(f"{_FILE} uk.diagnostics_sha256 must be a SHA-256 hex digest.")
    evaluated_on = part["exclusions_evaluated_on"]  # type: ignore[index]
    try:
        date.fromisoformat(evaluated_on)
    except (TypeError, ValueError):
        failures.append(
            f"{_FILE} uk.exclusions_evaluated_on must be an ISO date, got "
            f"{evaluated_on!r}."
        )
    return failures


def verification_report_shape_failures(report: object) -> list[str]:
    """What is malformed in ``report``, each a sentence naming the field.

    This checks the report by itself: its fields and their types, each
    group's verdict against its checks' results, and that the build was
    verified from a clean checkout. Whether the report describes a given
    release folder is the release contract's check.
    """

    if not isinstance(report, Mapping):
        return [f"{_FILE} must be a JSON object."]
    country = report.get("country")
    parts = VERIFICATION_REPORT_COUNTRY_PART_FIELDS
    expected_fields = {
        *VERIFICATION_REPORT_FIELDS,
        *([country] if country in parts else []),
    }
    failures: list[str] = []
    if country not in parts:
        failures.append(
            f"{_FILE} country must be one of {sorted(parts)}, got {country!r}."
        )
    if set(report) != expected_fields:
        failures.append(
            f"{_FILE} must carry exactly the fields of a {country!r} report; "
            f"missing {sorted(expected_fields - set(report))}, unexpected "
            f"{sorted(set(report) - expected_fields)}."
        )
        return failures

    schema = report["schema_version"]
    if type(schema) is not int or schema != VERIFICATION_REPORT_SCHEMA_VERSION:
        failures.append(
            f"{_FILE} schema_version must be the integer "
            f"{VERIFICATION_REPORT_SCHEMA_VERSION}, got {schema!r}."
        )
    if report["kind"] != VERIFICATION_REPORT_KIND:
        failures.append(
            f"{_FILE} kind must be {VERIFICATION_REPORT_KIND!r}, got "
            f"{report['kind']!r}."
        )
    if not _is_text(report["release"]):
        failures.append(f"{_FILE} release must be the release's name.")
    build = report["build"]
    if not isinstance(build, str) or not _BUILD_ID_RE.fullmatch(build):
        failures.append(
            f"{_FILE} build must be the build's ID, a safe folder name, got {build!r}."
        )
    if report["tier"] != "certified":
        failures.append(
            f"{_FILE} tier must be 'certified': only a US build has an evidence "
            "release, and a US build writes no verification report yet."
        )
    groups = report["groups"]
    group_failures = _groups_failures(groups)
    failures += group_failures
    failures += _results_failures(
        report["results"], groups if not group_failures else None
    )
    dataset = report["dataset"]
    size = dataset.get("size_bytes") if isinstance(dataset, Mapping) else None
    if not (
        _has_fields(dataset, _DATASET_FIELDS)
        and _is_bare_file_name(dataset["filename"])
        and _is_sha256(dataset["sha256"])
        and type(size) is int
        and size >= 0
    ):
        failures.append(
            f"{_FILE} dataset must carry exactly 'filename', a bare file name, "
            "'sha256', its SHA-256 hex digest, and 'size_bytes', its size."
        )
    check_file = report["check_file"]
    if not (
        _has_fields(check_file, _CHECK_FILE_FIELDS)
        and _is_bare_file_name(check_file["filename"])
        and all(
            _is_sha256(check_file[field])
            for field in ("sha256", "gates_manifest_sha256", "policy_sha256")
        )
    ):
        failures.append(
            f"{_FILE} check_file must carry exactly 'filename', a bare file name, "
            "'sha256', the SHA-256 of its bytes, and 'gates_manifest_sha256' and "
            "'policy_sha256', the digests of its entries."
        )
    code = report["code"]
    if not (
        _has_fields(code, _CODE_FIELDS)
        and _is_text(code["repository"])
        and _is_git_commit(code["git_commit"])
    ):
        failures.append(
            f"{_FILE} code must carry exactly 'repository', 'git_commit' (a "
            "40-character commit) and 'git_dirty'."
        )
    elif code["git_dirty"] is not False:
        failures.append(
            f"{_FILE} code.git_dirty must be false: verification runs from a "
            "clean checkout."
        )
    if not _is_git_commit(report["build_commit"]):
        failures.append(
            f"{_FILE} build_commit must be the 40-character commit that built "
            "the build."
        )
    changed = report["changed_since_build"]
    if not isinstance(changed, list) or not all(_is_text(path) for path in changed):
        failures.append(
            f"{_FILE} changed_since_build must be a list of the paths changed "
            "between the build's commit and the verifying commit."
        )
    build_record = report["build_record"]
    if not (
        _has_fields(build_record, ("sha256",)) and _is_sha256(build_record["sha256"])
    ):
        failures.append(
            f"{_FILE} build_record must carry exactly 'sha256', the SHA-256 "
            "hex digest of the build record file's bytes."
        )
    checks = report["checks"]
    if not isinstance(checks, Mapping):
        failures.append(f"{_FILE} checks must be an object of check reports.")
    else:
        for name, entry in checks.items():
            if not _is_text(name):
                failures.append(f"{_FILE} checks must be keyed by name.")
                continue
            failures += _file_reference_failures(entry, f"checks.{name}")
    if report["reform_validation"] is not None:
        failures += _file_reference_failures(
            report["reform_validation"], "reform_validation"
        )
    comparison = report["comparison"]
    if comparison is not None:
        if not (
            _has_fields(comparison, _COMPARISON_FIELDS)
            and isinstance(comparison["reference"], Mapping)
        ):
            failures.append(
                f"{_FILE} comparison must carry exactly 'reference', the build "
                "compared with, and 'report', the comparison's report; or be "
                "null."
            )
        else:
            failures += _file_reference_failures(
                comparison["report"], "comparison.report"
            )
    overrides = report["overrides"]
    allowed = (
        VERIFICATION_REPORT_OVERRIDES.get(country, ())
        if isinstance(country, str)
        else ()
    )
    if not isinstance(overrides, list) or overrides != [
        option for option in allowed if option in overrides
    ]:
        failures.append(
            f"{_FILE} overrides must be a list of the overrides verification "
            f"was given, each once, from {list(allowed)} in that order."
        )
    if country == "uk":
        build_group = groups.get("build", {}) if not group_failures else {}
        failures += _uk_part_failures(
            report["uk"],
            build_mode=build_group.get("mode"),
            build_verdict=build_group.get("verdict"),
        )
    return failures


def _ordered(value: object, fields: Iterable[str]) -> object:
    """``value`` with ``fields`` first in their order, when it is an object."""

    if not isinstance(value, Mapping):
        return value
    fields = tuple(fields)
    return {
        **{field: value[field] for field in fields if field in value},
        **{key: item for key, item in value.items() if key not in fields},
    }


def _in_overrides_order(overrides: object, *, country: object) -> object:
    """``overrides`` as a list in the build checks' order, when it is a list
    or a tuple; an option the country does not take goes last, for the shape
    check to name."""

    if not isinstance(overrides, list | tuple):
        return overrides
    order = (
        VERIFICATION_REPORT_OVERRIDES.get(country, ())
        if isinstance(country, str)
        else ()
    )
    return sorted(
        overrides,
        key=lambda option: order.index(option) if option in order else len(order),
    )


def compose_verification_report(
    *,
    country: str,
    release: str,
    build: str,
    modes: Mapping[str, str],
    results: Mapping[str, Mapping[str, Any]],
    dataset: Mapping[str, Any],
    check_file: Mapping[str, Any],
    code: Mapping[str, Any],
    build_commit: str,
    changed_since_build: Iterable[str],
    build_record: Mapping[str, Any],
    checks: Mapping[str, Mapping[str, Any]],
    reform_validation: Mapping[str, Any] | None,
    comparison: Mapping[str, Any] | None,
    overrides: Iterable[str] = (),
    uk: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The report of one verified build, its fields in the report's order.

    ``modes`` gives each check group its mode (:func:`parse_checks_modes`).
    ``results`` gives each check of the check file its group, phase,
    criticality, status and the statuses its check reports recorded; each
    group's verdict is computed from them (:func:`group_verdict`). Pass the
    country's part, ``uk``. ``overrides`` are the overrides of the build's
    checks verification was given, in any order; the report lists them in
    the build checks' order. The report is converted to plain JSON values
    (tuples become lists).

    Raises:
        VerificationReportError: Naming every malformed field, as
            :func:`verification_report_shape_failures` finds them, or a
            value JSON cannot hold.
    """

    groups = {
        group: {
            "mode": modes.get(group) if isinstance(modes, Mapping) else None,
            "verdict": group_verdict(
                str(modes.get(group)) if isinstance(modes, Mapping) else "",
                (
                    result
                    for result in (
                        results.values() if isinstance(results, Mapping) else ()
                    )
                    if isinstance(result, Mapping) and result.get("group") == group
                ),
            ),
        }
        for group in CHECK_GROUPS
    }
    report: dict[str, Any] = {
        "schema_version": VERIFICATION_REPORT_SCHEMA_VERSION,
        "kind": VERIFICATION_REPORT_KIND,
        "country": country,
        "release": release,
        "build": build,
        "tier": "certified",
        "groups": groups,
        "dataset": _ordered(dataset, _DATASET_FIELDS),
        "check_file": _ordered(check_file, _CHECK_FILE_FIELDS),
        "code": _ordered(code, _CODE_FIELDS),
        "build_commit": build_commit,
        "changed_since_build": (
            list(changed_since_build)
            if isinstance(changed_since_build, list | tuple)
            else changed_since_build
        ),
        "build_record": build_record,
        "checks": (
            {name: _ordered(entry, _FILE_FIELDS) for name, entry in checks.items()}
            if isinstance(checks, Mapping)
            else checks
        ),
        "results": (
            {
                check_id: _ordered(result, _RESULT_FIELDS)
                for check_id, result in results.items()
            }
            if isinstance(results, Mapping)
            else results
        ),
        "reform_validation": _ordered(reform_validation, _FILE_FIELDS),
        "comparison": _ordered(comparison, _COMPARISON_FIELDS),
        "overrides": _in_overrides_order(overrides, country=country),
    }
    if uk is not None:
        report["uk"] = _ordered(uk, VERIFICATION_REPORT_COUNTRY_PART_FIELDS["uk"])
    try:
        report = json.loads(json.dumps(report, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise VerificationReportError(
            [f"{_FILE} must be plain JSON: {error}."]
        ) from error
    failures = verification_report_shape_failures(report)
    if failures:
        raise VerificationReportError(failures)
    return report
