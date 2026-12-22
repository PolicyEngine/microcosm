"""The record a certified build ships: ``release_certification.json``.

Certification writes one record of this kind into the release folder of each
US national, US evidence and UK national build (tracker task 7b · 6). It
names the release and the build, the dataset it certifies, the commit that
certified it and the commit that built it, the build record, by the SHA-256
of the build record file's bytes in both countries (a US build record also
carries a digest of itself, ``record_sha256``, which the record does not
use), and each check report certification wrote, by file name and SHA-256,
and the overrides
of the build's checks certification was given, ``overrides``: options of
:mod:`microcosm.data.build_checks`, in the order the build manifest's
``build_checks`` record lists them (:data:`RELEASE_CERTIFICATION_OVERRIDES`).
Overrides given to upload are not in the record: upload writes the
``build_checks`` record of a US build whose final checks refused it after
scoring, listing them with the record's, and the release contract requires
``build_checks`` to list every override the record lists, so that record
holds all of a build's overrides.
It ends with the country's own part, ``us`` or ``uk``: exactly one, matching
``country``. The record never names the manifests; the release manifest
lists the record as the artifact :data:`RELEASE_CERTIFICATION_ARTIFACT_KEY`.

:func:`compose_release_certification` builds a record and refuses a
malformed one. :func:`release_certification_shape_failures` is the check it
uses, which the release contract (:mod:`microcosm.data.contract`) runs before
it binds a record to the release folder and its manifests. This module
imports nothing else from the package, so the contract and the build package
can both import it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any

__all__ = [
    "RELEASE_CERTIFICATION_ARTIFACT_KEY",
    "RELEASE_CERTIFICATION_ARTIFACT_KIND",
    "RELEASE_CERTIFICATION_COUNTRY_PART_FIELDS",
    "RELEASE_CERTIFICATION_FIELDS",
    "RELEASE_CERTIFICATION_FILENAME",
    "RELEASE_CERTIFICATION_KIND",
    "RELEASE_CERTIFICATION_OVERRIDES",
    "RELEASE_CERTIFICATION_SCHEMA_VERSION",
    "RELEASE_CERTIFICATION_TIERS",
    "RELEASE_CERTIFICATION_US_CHECK_FILES",
    "ReleaseCertificationError",
    "compose_release_certification",
    "release_certification_shape_failures",
]

RELEASE_CERTIFICATION_FILENAME = "release_certification.json"
RELEASE_CERTIFICATION_KIND = "microcosm_release_certification"
RELEASE_CERTIFICATION_SCHEMA_VERSION = 1
#: The release manifest lists the record under this key, with this artifact
#: kind (the kind the UK assembler gives every evidence file).
RELEASE_CERTIFICATION_ARTIFACT_KEY = "release_certification"
RELEASE_CERTIFICATION_ARTIFACT_KIND = "diagnostics"
#: ``evidence`` is the tier of a build of the US evidence release, and of no
#: other build.
RELEASE_CERTIFICATION_TIERS = ("certified", "evidence")
#: Every record's fields, in the order the record carries them, before its
#: country part.
RELEASE_CERTIFICATION_FIELDS = (
    "schema_version",
    "kind",
    "country",
    "release",
    "build",
    "tier",
    "certified",
    "dataset",
    "code",
    "build_commit",
    "changed_since_build",
    "build_record",
    "checks",
    "reform_validation",
    "comparison",
    "overrides",
)
#: The overrides of a build's checks, in the order the build manifest's
#: ``build_checks`` record lists them: ``ALLOW_INCOMPLETE_REFORM_VALIDATION``
#: and ``ALLOW_MISSING_STAGING`` in :mod:`microcosm.data.build_checks`, which
#: imports the release contract, which imports this module.
_BUILD_CHECKS_OVERRIDES = (
    "--allow-incomplete-reform-validation",
    "--allow-missing-staging",
)
#: The overrides each country's certification takes. A UK build's checks run
#: no reform validation, so a UK certification takes only the staging one.
RELEASE_CERTIFICATION_OVERRIDES: Mapping[str, tuple[str, ...]] = {
    "us": _BUILD_CHECKS_OVERRIDES,
    "uk": ("--allow-missing-staging",),
}
#: The US check set: the check reports a US record names in ``checks``,
#: each keyed by its release-manifest artifact key, when the build wrote it.
#: First the reports certification writes, then the build's check evidence
#: (``US_RELEASE_GATE_EVIDENCE_FILES`` in the US builder,
#: ``tools/build_us_fiscal_refresh_release.py``). The release contract
#: requires a US record to name each one the release manifest lists. Reform
#: validation is the record's own ``reform_validation`` field, and
#: diagnostics the release manifest does not list are left out.
RELEASE_CERTIFICATION_US_CHECK_FILES: Mapping[str, str] = {
    "demographics": "demographics.json",
    "us_ssi_social_security_holdout": "us_ssi_social_security_holdout.json",
    "us_medicare_irmaa_holdout": "us_medicare_irmaa_holdout.json",
    "us_population_structure_holdout": "us_population_structure_holdout.json",
    "us_source_coverage": "us_source_coverage.json",
    "us_aca_take_up": "us_aca_take_up.json",
    "us_medicaid_take_up": "us_medicaid_take_up.json",
    "esi_premiums": "esi_premiums.json",
    "input_coverage": "input_coverage.json",
    "input_mass_parity": "input_mass_parity.json",
    "qrf_tail_concentration": "qrf_tail_concentration.json",
    "reform_coverage_smoke": "reform_coverage_smoke.json",
    "stored_inputs": "stored_inputs.json",
}
#: Each country's part, the record's last field, and that part's fields.
RELEASE_CERTIFICATION_COUNTRY_PART_FIELDS: Mapping[str, tuple[str, ...]] = {
    # The owners of each recorded failure at the evidence tier, null at the
    # certified tier; and the summary of the comparison the record names,
    # each build's weighted loss and how many targets each fits more
    # closely, null when it names none (microcosm#1889).
    "us": ("evidence_failure_owners", "comparison_summary"),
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
_DATASET_FIELDS = ("filename", "sha256", "size_bytes")
_CODE_FIELDS = ("repository", "git_commit", "git_dirty")
_FILE_FIELDS = ("filename", "sha256")
_COMPARISON_FIELDS = ("reference", "report")
_OWNERS_FIELDS = ("standing_register", "per_run_file_sha256")
_REGISTER_FIELDS = ("path", "sha256")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
#: A build ID: the name of the build's folder in its release.
_BUILD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_FILE = RELEASE_CERTIFICATION_FILENAME


class ReleaseCertificationError(ValueError):
    """The record a writer composed is malformed.

    Attributes:
        failures: Every malformed field, each a sentence naming it.
    """

    def __init__(self, failures: Iterable[str]) -> None:
        self.failures = list(failures)
        listed = "\n".join(f"  - {failure}" for failure in self.failures)
        super().__init__(f"{_FILE} is malformed:\n{listed}")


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


def _us_part_failures(part: object, *, tier: object, comparison: object) -> list[str]:
    if not _has_fields(part, RELEASE_CERTIFICATION_COUNTRY_PART_FIELDS["us"]):
        return [
            f"{_FILE} us must carry exactly "
            f"{list(RELEASE_CERTIFICATION_COUNTRY_PART_FIELDS['us'])}."
        ]
    failures = _evidence_failure_owners_failures(
        part["evidence_failure_owners"],  # type: ignore[index]
        tier=tier,
    )
    summary = part["comparison_summary"]  # type: ignore[index]
    if comparison is None and summary is not None:
        failures.append(
            f"{_FILE} us.comparison_summary must be null when the record names "
            "no comparison."
        )
    elif comparison is not None and not isinstance(summary, Mapping):
        failures.append(
            f"{_FILE} us.comparison_summary must be the comparison's summary, an "
            "object, when the record names a comparison."
        )
    return failures


def _evidence_failure_owners_failures(owners: object, *, tier: object) -> list[str]:
    if owners is None:
        if tier == "evidence":
            return [
                f"{_FILE} us.evidence_failure_owners must name the failure "
                "owners at the evidence tier."
            ]
        return []
    if tier != "evidence":
        return [
            f"{_FILE} us.evidence_failure_owners must be null at the certified "
            "tier: only an evidence-tier build ships with recorded failures."
        ]
    register = owners.get("standing_register") if isinstance(owners, Mapping) else None
    if not (
        _has_fields(owners, _OWNERS_FIELDS)
        and _has_fields(register, _REGISTER_FIELDS)
        and _is_text(register["path"])  # type: ignore[index]
        and _is_sha256(register["sha256"])  # type: ignore[index]
        and (
            owners["per_run_file_sha256"] is None  # type: ignore[index]
            or _is_sha256(owners["per_run_file_sha256"])  # type: ignore[index]
        )
    ):
        return [
            f"{_FILE} us.evidence_failure_owners must carry exactly "
            "'standing_register' ({'path', 'sha256'}) and "
            "'per_run_file_sha256' (a SHA-256 hex digest or null)."
        ]
    return []


def _uk_part_failures(part: object) -> list[str]:
    fields = RELEASE_CERTIFICATION_COUNTRY_PART_FIELDS["uk"]
    if not _has_fields(part, fields):
        return [f"{_FILE} uk must carry exactly {list(fields)}."]
    failures = []
    if not _is_text(part["candidate_name"]):  # type: ignore[index]
        failures.append(f"{_FILE} uk.candidate_name must be a non-empty string.")
    for field in (
        "parent_spine",
        "since_baseline",
        "parts",
        "spec",
        "doctrine",
        "score_evaluation",
    ):
        if not isinstance(part[field], Mapping):  # type: ignore[index]
            failures.append(f"{_FILE} uk.{field} must be an object.")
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


def release_certification_shape_failures(record: object) -> list[str]:
    """What is malformed in ``record``, each a sentence naming the field.

    This checks the record by itself: its fields and their types, the tier's
    agreement with the country and with the US part, the US part's
    comparison summary's agreement with the comparison, and that the build
    was certified from a clean checkout. Whether the record describes a given
    release folder is the release contract's check.
    """

    if not isinstance(record, Mapping):
        return [f"{_FILE} must be a JSON object."]
    country = record.get("country")
    parts = RELEASE_CERTIFICATION_COUNTRY_PART_FIELDS
    part_name = (
        country
        if country in parts
        else next((name for name in parts if name in record), None)
    )
    expected_fields = {
        *RELEASE_CERTIFICATION_FIELDS,
        *([part_name] if part_name else []),
    }
    failures: list[str] = []
    if country not in parts:
        failures.append(
            f"{_FILE} country must be one of {sorted(parts)}, got {country!r}."
        )
    if set(record) != expected_fields:
        failures.append(
            f"{_FILE} must carry exactly the fields of a {part_name!r} record; "
            f"missing {sorted(expected_fields - set(record))}, unexpected "
            f"{sorted(set(record) - expected_fields)}."
        )
        return failures

    schema = record["schema_version"]
    if type(schema) is not int or schema != RELEASE_CERTIFICATION_SCHEMA_VERSION:
        failures.append(
            f"{_FILE} schema_version must be the integer "
            f"{RELEASE_CERTIFICATION_SCHEMA_VERSION}, got {schema!r}."
        )
    if record["kind"] != RELEASE_CERTIFICATION_KIND:
        failures.append(
            f"{_FILE} kind must be {RELEASE_CERTIFICATION_KIND!r}, got "
            f"{record['kind']!r}."
        )
    if not _is_text(record["release"]):
        failures.append(f"{_FILE} release must be the release's name.")
    build = record["build"]
    if not isinstance(build, str) or not _BUILD_ID_RE.fullmatch(build):
        failures.append(
            f"{_FILE} build must be the build's ID, a safe folder name, got {build!r}."
        )
    tier = record["tier"]
    if tier not in RELEASE_CERTIFICATION_TIERS:
        failures.append(
            f"{_FILE} tier must be one of {list(RELEASE_CERTIFICATION_TIERS)}, "
            f"got {tier!r}."
        )
    elif country == "uk" and tier != "certified":
        failures.append(
            f"{_FILE} tier must be 'certified' for a UK build: only the US has "
            "an evidence release."
        )
    if record["certified"] is not True:
        failures.append(
            f"{_FILE} certified must be true: certification writes a record "
            "only for a build it certified."
        )
    dataset = record["dataset"]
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
    code = record["code"]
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
            f"{_FILE} code.git_dirty must be false: certification runs from a "
            "clean checkout."
        )
    if not _is_git_commit(record["build_commit"]):
        failures.append(
            f"{_FILE} build_commit must be the 40-character commit that built "
            "the build."
        )
    changed = record["changed_since_build"]
    if not isinstance(changed, list) or not all(_is_text(path) for path in changed):
        failures.append(
            f"{_FILE} changed_since_build must be a list of the paths changed "
            "between the build's commit and the certifying commit."
        )
    build_record = record["build_record"]
    if not (
        _has_fields(build_record, ("sha256",)) and _is_sha256(build_record["sha256"])
    ):
        failures.append(
            f"{_FILE} build_record must carry exactly 'sha256', the SHA-256 "
            "hex digest of the build record file's bytes."
        )
    checks = record["checks"]
    if not isinstance(checks, Mapping):
        failures.append(f"{_FILE} checks must be an object of check reports.")
    else:
        for name, entry in checks.items():
            if not _is_text(name):
                failures.append(f"{_FILE} checks must be keyed by name.")
                continue
            failures += _file_reference_failures(entry, f"checks.{name}")
    if record["reform_validation"] is not None:
        failures += _file_reference_failures(
            record["reform_validation"], "reform_validation"
        )
    comparison = record["comparison"]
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
    overrides = record["overrides"]
    allowed = (
        RELEASE_CERTIFICATION_OVERRIDES.get(country, ())
        if isinstance(country, str)
        else ()
    )
    if not isinstance(overrides, list) or overrides != [
        option for option in allowed if option in overrides
    ]:
        failures.append(
            f"{_FILE} overrides must be a list of the overrides certification "
            f"was given, each once, from {list(allowed)} in that order."
        )
    if country == "us":
        failures += _us_part_failures(
            record["us"], tier=tier, comparison=record["comparison"]
        )
    elif country == "uk":
        failures += _uk_part_failures(record["uk"])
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


def _listed(value: object) -> object:
    return list(value) if isinstance(value, list | tuple) else value


def _in_build_checks_order(overrides: object) -> object:
    """``overrides`` as a list in the build checks' order, when it is a list
    or a tuple; an option they do not take goes last, for the shape check to
    name."""

    if not isinstance(overrides, list | tuple):
        return overrides
    order = _BUILD_CHECKS_OVERRIDES
    return sorted(
        overrides,
        key=lambda option: order.index(option) if option in order else len(order),
    )


def compose_release_certification(
    *,
    country: str,
    release: str,
    build: str,
    tier: str,
    dataset: Mapping[str, Any],
    code: Mapping[str, Any],
    build_commit: str,
    changed_since_build: Iterable[str],
    build_record: Mapping[str, Any],
    checks: Mapping[str, Mapping[str, Any]],
    reform_validation: Mapping[str, Any] | None,
    comparison: Mapping[str, Any] | None,
    overrides: Iterable[str] = (),
    us: Mapping[str, Any] | None = None,
    uk: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The record of one certified build, its fields in the record's order.

    Pass exactly one of ``us`` and ``uk``, the part of ``country``.
    ``overrides`` are the overrides of the build's checks certification was
    given (:data:`RELEASE_CERTIFICATION_OVERRIDES`), in any order; the record
    lists them in the build checks' order. The record is converted to plain
    JSON values (tuples become lists).

    Raises:
        ReleaseCertificationError: Naming every malformed field, as
            :func:`release_certification_shape_failures` finds them, or a
            value JSON cannot hold.
    """

    record: dict[str, Any] = {
        "schema_version": RELEASE_CERTIFICATION_SCHEMA_VERSION,
        "kind": RELEASE_CERTIFICATION_KIND,
        "country": country,
        "release": release,
        "build": build,
        "tier": tier,
        "certified": True,
        "dataset": _ordered(dataset, _DATASET_FIELDS),
        "code": _ordered(code, _CODE_FIELDS),
        "build_commit": build_commit,
        "changed_since_build": _listed(changed_since_build),
        "build_record": build_record,
        "checks": (
            {name: _ordered(entry, _FILE_FIELDS) for name, entry in checks.items()}
            if isinstance(checks, Mapping)
            else checks
        ),
        "reform_validation": _ordered(reform_validation, _FILE_FIELDS),
        "comparison": _ordered(comparison, _COMPARISON_FIELDS),
        "overrides": _in_build_checks_order(overrides),
    }
    for part_name, part in (("us", us), ("uk", uk)):
        if part is not None:
            record[part_name] = _ordered(
                part, RELEASE_CERTIFICATION_COUNTRY_PART_FIELDS[part_name]
            )
    try:
        record = json.loads(json.dumps(record, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ReleaseCertificationError(
            [f"{_FILE} must be plain JSON: {error}."]
        ) from error
    failures = release_certification_shape_failures(record)
    if failures:
        raise ReleaseCertificationError(failures)
    return record
