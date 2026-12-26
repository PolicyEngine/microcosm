"""The verification report model and the JSON Schema generated from it.

The pydantic models stay the authority. These tests hold the committed schema
equal to what the models generate, check each release's fixture against the
models and the committed schema, pin what both refuse (a verdict other than
``passed`` or ``failed`` among them), and keep the schema's list of rules it
doesn't express complete. The generator tool's test is in
``test_check_results_schema.py``, because one tool writes both schemas.
"""

from __future__ import annotations

import hashlib
import json
from functools import cache

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from microcosm import diagnostics
from test_support.microcosm_diagnostics.json_schema import (
    DocumentMutation,
    all_of,
    committed_check_schema_errors,
    delete_value,
    json_schema_errors,
    load_strict_json,
    model_validator_names,
    set_value,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-diagnostics")
FIXTURES = _TEST_PATHS.tests / "fixtures"
DRAFT_2020_12 = "https://json-schema.org/draft/2020-12/schema"
#: The documented location consumers that don't install the package read.
PUBLISHED_SCHEMA_PATH = (
    "packages/microcosm-diagnostics/src/microcosm/diagnostics/schemas/"
    "verification_report.v1.schema.json"
)
RELEASES = (
    "microcosm-us-2024-national",
    "microcosm-us-2024-local",
    "microcosm-uk-2024-25-national",
    "microcosm-uk-2024-25-dense",
)
#: A full build that passed; a build with a reduced part; a build that failed.
PASSED = "microcosm-us-2024-local"
REDUCED = "microcosm-us-2024-national"
FAILED = "microcosm-uk-2024-25-dense"


@cache
def _fixture_text(kind: str, release: str) -> str:
    return (FIXTURES / kind / f"{release}.json").read_text(encoding="utf-8")


def _fixture(release: str) -> dict:
    """A fresh copy per test, so no test can change another's document."""

    return load_strict_json(_fixture_text("verification_report", release))


def _document(release: str, mutation: DocumentMutation | None) -> dict:
    document = _fixture(release)
    if mutation is not None:
        mutation(document)
    return document


@cache
def _generated_schema_text() -> str:
    return json.dumps(diagnostics.verification_report_v1_json_schema())


def _generated_schema() -> dict:
    return json.loads(_generated_schema_text())


def test_generated_schema_declares_draft_2020_12_and_passes_its_metaschema() -> None:
    schema = _generated_schema()

    assert schema["$schema"] == DRAFT_2020_12
    assert schema["$id"] == "verification_report.v1.schema.json"
    assert schema["title"] == "Microcosm verification report, schema 1"
    assert diagnostics.VERIFICATION_REPORT_V1_JSON_SCHEMA_ID == schema["$id"]
    Draft202012Validator.check_schema(schema)


def test_generated_schema_pins_version_and_kind_and_forbids_undeclared_fields() -> None:
    schema = _generated_schema()
    object_definitions = {
        name: definition
        for name, definition in schema["$defs"].items()
        if definition.get("type") == "object"
    }

    assert schema["properties"]["schema_version"]["const"] == 1
    assert schema["properties"]["kind"]["const"] == "microcosm_verification_report"
    assert diagnostics.VERIFICATION_REPORT_SCHEMA_VERSION == 1
    assert diagnostics.VERIFICATION_REPORT_KIND == "microcosm_verification_report"
    assert schema["additionalProperties"] is False
    assert {"ReportGroupV1", "ReportGroupsV1", "ReportFileV1"} <= set(
        object_definitions
    )
    assert all(
        definition["additionalProperties"] is False
        for definition in object_definitions.values()
    )
    assert schema["properties"]["verdict"]["enum"] == ["passed", "failed"]


@pytest.mark.parametrize("release", RELEASES)
def test_release_fixture_passes_the_models_and_the_committed_schema(
    release: str,
) -> None:
    document = _fixture(release)

    model = diagnostics.VerificationReportV1.model_validate(document)

    assert model.release == release
    assert committed_check_schema_errors(document) == []
    assert json.loads(model.model_dump_json()) == document


@pytest.mark.parametrize("release", RELEASES)
def test_release_fixture_reports_on_its_check_results_fixture(release: str) -> None:
    # What the models can't check, because they don't read check_results.json:
    # the report binds the file by its bytes, is a release candidate exactly
    # when the release's deciding part ran as one and no part is reduced
    # (report_release_candidate), lists every reduced part's reduction, gives
    # the build group the least strict mode of its parts, and counts every
    # entry and names each one that blocks and each one a waiver excused.
    report = _fixture(release)
    check_results_text = _fixture_text("check_results", release)
    parts = load_strict_json(check_results_text)["parts"]
    check_results = diagnostics.CheckResultsV1.model_validate(
        load_strict_json(check_results_text)
    )

    assert report["check_results"] == {
        "path": "check_results.json",
        "sha256": hashlib.sha256(check_results_text.encode("utf-8")).hexdigest(),
    }
    assert report["release_candidate"] is diagnostics.report_release_candidate(
        release, check_results.parts
    )
    assert report["reduced_parts"] == {
        part["part"]: part["run"]["reduced_build"]
        for part in parts
        if part["run"]["reduced_build"] is not None
    }
    outcomes = [
        outcome
        for part in parts
        for stage in part["stages"]
        for outcome in stage["outcomes"]
    ]
    groups = report["groups"]
    assert groups["build"]["mode"] == diagnostics.least_strict_check_group_mode(
        part["run"]["mode"]
        for part in parts
        if part["part"] not in {"national_promotion", "local_promotion"}
    )
    assert groups["build"]["entries"] + groups["promotion"]["entries"] == len(outcomes)
    assert groups["build"]["blocking"] + groups["promotion"]["blocking"] == [
        outcome["entry"] for outcome in outcomes if outcome["blocking"]
    ]
    assert groups["build"]["waived"] + groups["promotion"]["waived"] == [
        outcome["entry"] for outcome in outcomes if outcome["waived"]
    ]


def test_a_fixture_lists_a_waived_outcome() -> None:
    # 3.1 · 3's automatic promotion refuses a build with a waived outcome, so
    # the report names each one beside the entries that block.
    assert _fixture(REDUCED)["groups"]["build"]["waived"] == [
        "us_base_geography_ladder"
    ]


def test_a_waived_entry_is_never_also_blocking() -> None:
    # A waiver excuses a measured failure, so the outcome it excuses never
    # blocks: an id listed as both is refused, as are repeats and more ids
    # than the group's entries.
    document = _fixture(FAILED)
    document["groups"]["build"]["waived"] = ["uk_local_weight_ess"]

    with pytest.raises(ValidationError, match="both waived and blocking"):
        diagnostics.VerificationReportV1.model_validate(document)
    assert "waived" in _generated_schema()["$defs"]["ReportGroupV1"]["required"]


def test_a_fixture_covers_parts_that_ran_in_different_modes() -> None:
    parts = load_strict_json(_fixture_text("check_results", REDUCED))["parts"]

    assert [part["run"]["mode"] for part in parts] == ["enforce", "report", "enforce"]
    assert _fixture(REDUCED)["groups"]["build"]["mode"] == "report"


def test_fixtures_cover_a_passed_a_reduced_and_a_failed_build() -> None:
    passed, reduced, failed = (
        _fixture(release) for release in (PASSED, REDUCED, FAILED)
    )

    assert (passed["verdict"], passed["release_candidate"]) == ("passed", True)
    assert (reduced["verdict"], reduced["release_candidate"]) == ("passed", False)
    assert reduced["reduced_parts"]
    assert failed["verdict"] == "failed"
    assert failed["groups"]["build"]["blocking"]


def test_generated_schema_enumerates_the_group_modes() -> None:
    group = _generated_schema()["$defs"]["ReportGroupV1"]["properties"]

    assert group["mode"]["enum"] == list(diagnostics.CHECK_GROUP_MODES)
    assert "least strict" in group["mode"]["description"]


def _skip_build_group(document: dict) -> None:
    """A build whose checks, in some part or in all, were skipped."""

    document["groups"]["build"].update(mode="skip", verdict="failed")
    document["verdict"] = "failed"


@pytest.mark.parametrize(
    ("release", "mutation"),
    [
        pytest.param(
            PASSED,
            all_of(_skip_build_group, set_value(("groups", "build", "entries"), 0)),
            id="skipped-group",
        ),
        pytest.param(
            PASSED, _skip_build_group, id="skipped-group-with-entries-of-other-parts"
        ),
        pytest.param(
            FAILED,
            _skip_build_group,
            id="skipped-group-with-blocking-entries-of-other-parts",
        ),
        pytest.param(
            PASSED,
            set_value(("groups", "build", "mode"), "report"),
            id="passed-group-that-only-recorded",
        ),
    ],
)
def test_models_and_schema_accept_each_valid_form(
    release: str, mutation: DocumentMutation
) -> None:
    document = _document(release, mutation)

    diagnostics.VerificationReportV1.model_validate(document)

    assert json_schema_errors(document, _generated_schema()) == []


@pytest.mark.parametrize(
    "verdict",
    [
        pytest.param("blocked", id="blocked"),
        pytest.param("error", id="error"),
        pytest.param("warning", id="warning"),
        pytest.param("PASSED", id="upper-case"),
        pytest.param("", id="empty"),
        pytest.param(None, id="null"),
        pytest.param(True, id="boolean"),
    ],
)
def test_verdict_other_than_passed_or_failed_is_refused_by_models_and_committed_schema(
    verdict: object,
) -> None:
    document = _document(PASSED, set_value(("verdict",), verdict))

    errors = committed_check_schema_errors(document)

    assert any(error.startswith("$.verdict: ") for error in errors), errors
    with pytest.raises(ValidationError, match="verdict"):
        diagnostics.VerificationReportV1.model_validate(document)


@pytest.mark.parametrize(
    ("release", "mutation", "error_path"),
    [
        pytest.param(PASSED, delete_value(("groups",)), "$", id="missing-groups"),
        pytest.param(PASSED, set_value(("unexpected",), 1), "$", id="undeclared-field"),
        pytest.param(
            PASSED,
            set_value(("schema_version",), 2),
            "$.schema_version",
            id="schema-version-2",
        ),
        pytest.param(
            PASSED,
            set_value(("kind",), "microcosm_release_certification"),
            "$.kind",
            id="another-kind",
        ),
        pytest.param(
            PASSED,
            set_value(("groups", "build", "verdict"), "skipped"),
            "$.groups.build.verdict",
            id="unknown-group-verdict",
        ),
        pytest.param(
            PASSED,
            set_value(("groups", "build", "mode"), "skipped"),
            "$.groups.build.mode",
            id="unknown-group-mode",
        ),
        pytest.param(
            PASSED,
            delete_value(("groups", "promotion", "mode")),
            "$.groups.promotion",
            id="group-without-mode",
        ),
        pytest.param(
            PASSED,
            delete_value(("groups", "promotion")),
            "$.groups",
            id="missing-promotion-group",
        ),
        pytest.param(
            PASSED,
            set_value(("groups", "nightly"), {"verdict": "passed", "entries": 0}),
            "$.groups",
            id="undeclared-group",
        ),
        pytest.param(
            PASSED,
            set_value(("groups", "build", "entries"), -1),
            "$.groups.build.entries",
            id="negative-entry-count",
        ),
        pytest.param(
            PASSED,
            set_value(("build_commit",), "abc1234"),
            "$.build_commit",
            id="short-commit",
        ),
        pytest.param(
            PASSED,
            set_value(("verified_at",), "2026-12-12 09:15:44"),
            "$.verified_at",
            id="time-without-t-and-z",
        ),
        pytest.param(
            PASSED,
            set_value(("verified_at",), "2026-12-12T09:15:44+00:00"),
            "$.verified_at",
            id="time-with-offset",
        ),
        pytest.param(
            PASSED,
            set_value(("verified_at",), "2026-12-12T09:15:44.5Z"),
            "$.verified_at",
            id="time-below-the-second",
        ),
        pytest.param(
            REDUCED,
            delete_value(("reduced_parts", "national", "household_cap")),
            "$.reduced_parts.national",
            id="reduction-without-both-keys",
        ),
        pytest.param(
            PASSED,
            set_value(("data_files", 0, "sha256"), "A" * 64),
            "$.data_files[0].sha256",
            id="uppercase-digest",
        ),
        pytest.param(
            PASSED,
            delete_value(("check_results", "sha256")),
            "$.check_results",
            id="check-results-without-digest",
        ),
        pytest.param(
            PASSED,
            set_value(("release_candidate",), "true"),
            "$.release_candidate",
            id="string-for-boolean",
        ),
    ],
)
def test_generated_schema_and_models_reject_invalid_documents(
    release: str,
    mutation: DocumentMutation,
    error_path: str,
) -> None:
    document = _document(release, mutation)

    errors = json_schema_errors(document, _generated_schema())

    assert any(error.startswith(f"{error_path}: ") for error in errors), errors
    with pytest.raises(ValidationError):
        diagnostics.VerificationReportV1.model_validate(document)


def test_generated_schema_and_models_reject_an_array_document() -> None:
    assert json_schema_errors([], _generated_schema())
    with pytest.raises(ValidationError):
        diagnostics.VerificationReportV1.model_validate([])


def _repeat_data_file(document: dict) -> None:
    document["data_files"].append(dict(document["data_files"][0]))


#: One or more documents per documented gap: the generated schema accepts
#: each, and the models refuse it with the given message.
GAP_CASES = [
    pytest.param(
        "finite-numbers",
        REDUCED,
        set_value(("reduced_parts", "national", "sample_fraction"), float("nan")),
        "must be finite or null",
        id="finite-numbers",
    ),
    pytest.param(
        "strict-integers",
        PASSED,
        set_value(("groups", "build", "entries"), 5.0),
        "valid integer",
        id="strict-integers",
    ),
    pytest.param(
        "non-blank-text",
        PASSED,
        set_value(("build",), " "),
        "non-whitespace",
        id="non-blank-text",
    ),
    pytest.param(
        "pattern-anchoring",
        PASSED,
        set_value(("build_commit",), "a" * 40 + "\n"),
        "should match pattern",
        id="pattern-anchoring",
    ),
    pytest.param(
        "utc-timestamp",
        PASSED,
        set_value(("verified_at",), "2026-13-12T09:15:44Z"),
        "UTC time to the second",
        id="month-13",
    ),
    pytest.param(
        "utc-timestamp",
        PASSED,
        set_value(("verified_at",), "2026-12-12T09:61:44Z"),
        "UTC time to the second",
        id="minute-61",
    ),
    pytest.param(
        "reduced-build",
        REDUCED,
        set_value(
            ("reduced_parts", "national"),
            {"sample_fraction": None, "household_cap": None},
        ),
        "states a sample_fraction, a household_cap or both",
        id="reduction-of-nothing",
    ),
    pytest.param(
        "group-verdict",
        PASSED,
        all_of(
            set_value(("verdict",), "failed"),
            set_value(("groups", "build", "verdict"), "failed"),
        ),
        "a group fails exactly when at least one of its entries blocks",
        id="failed-group-without-blocking-entry",
    ),
    pytest.param(
        "group-verdict",
        FAILED,
        all_of(
            set_value(("verdict",), "passed"),
            set_value(("groups", "build", "verdict"), "passed"),
        ),
        "a group fails exactly when at least one of its entries blocks",
        id="passed-group-with-blocking-entry",
    ),
    pytest.param(
        "group-verdict",
        PASSED,
        set_value(("groups", "promotion", "mode"), "skip"),
        "at least one of its entries blocks or its mode is skip",
        id="passed-group-that-was-skipped",
    ),
    pytest.param(
        "group-verdict",
        FAILED,
        set_value(
            ("groups", "build", "blocking"),
            ["uk_local_weight_ess", "uk_local_weight_ess"],
        ),
        r"blocking entries \['uk_local_weight_ess'\] are repeated",
        id="repeated-blocking-entry",
    ),
    pytest.param(
        "group-verdict",
        FAILED,
        set_value(("groups", "build", "entries"), 0),
        "1 blocking entries are more than the group's 0 entries",
        id="more-blocking-entries-than-entries",
    ),
    pytest.param(
        "group-waived",
        FAILED,
        set_value(("groups", "build", "waived"), ["uk_local_weight_ess"]),
        r"entries \['uk_local_weight_ess'\] are both waived and blocking",
        id="waived-entry-that-blocks",
    ),
    pytest.param(
        "group-waived",
        REDUCED,
        set_value(
            ("groups", "build", "waived"),
            ["us_base_geography_ladder", "us_base_geography_ladder"],
        ),
        r"waived entries \['us_base_geography_ladder'\] are repeated",
        id="repeated-waived-entry",
    ),
    pytest.param(
        "group-waived",
        REDUCED,
        set_value(("groups", "build", "entries"), 0),
        "1 blocking or waived entries are more than the group's 0 entries",
        id="more-waived-entries-than-entries",
    ),
    pytest.param(
        "report-verdict",
        PASSED,
        set_value(("verdict",), "failed"),
        "a report passes exactly when both of its groups pass",
        id="failed-report-with-passed-groups",
    ),
    pytest.param(
        "report-verdict",
        FAILED,
        set_value(("verdict",), "passed"),
        "a report passes exactly when both of its groups pass",
        id="passed-report-with-failed-group",
    ),
    pytest.param(
        "release-candidate-not-reduced",
        REDUCED,
        set_value(("release_candidate",), True),
        r"a release candidate has no reduced part, but \['national'\]",
        id="reduced-release-candidate",
    ),
    pytest.param(
        "unique-data-files",
        PASSED,
        _repeat_data_file,
        r"data_files paths \['microcosm_us_2024_acs_local.h5'\] are repeated",
        id="repeated-data-file",
    ),
]


@pytest.mark.parametrize(("gap_key", "release", "mutation", "model_error"), GAP_CASES)
def test_generated_schema_accepts_documents_only_the_models_reject(
    gap_key: str,
    release: str,
    mutation: DocumentMutation,
    model_error: str,
) -> None:
    documented_keys = {
        gap.key for gap in diagnostics.VERIFICATION_REPORT_V1_JSON_SCHEMA_GAPS
    }
    document = _document(release, mutation)

    assert gap_key in documented_keys
    assert json_schema_errors(document, _generated_schema()) == []
    with pytest.raises(ValidationError, match=model_error):
        diagnostics.VerificationReportV1.model_validate(document)


def test_every_documented_gap_has_a_characterizing_document() -> None:
    documented_keys = [
        gap.key for gap in diagnostics.VERIFICATION_REPORT_V1_JSON_SCHEMA_GAPS
    ]
    characterized_keys = {case.values[0] for case in GAP_CASES}

    assert len(documented_keys) == len(set(documented_keys))
    assert set(documented_keys) == characterized_keys


def test_every_model_validator_is_documented_as_a_schema_gap() -> None:
    model_validators = model_validator_names(
        diagnostics.VerificationReportV1.__pydantic_core_schema__
    )
    documented_validators = {
        validator
        for gap in diagnostics.VERIFICATION_REPORT_V1_JSON_SCHEMA_GAPS
        for validator in gap.validators
    }

    assert "VerificationReportV1.verdict_matches_groups" in model_validators
    assert documented_validators == model_validators


def test_generated_schema_description_lists_every_gap() -> None:
    description = _generated_schema()["description"]

    assert "microcosm.diagnostics.VerificationReportV1" in description
    assert diagnostics.CHECK_SCHEMAS_V1_JSON_SCHEMA_LITERAL_NOTE in description
    for gap in diagnostics.VERIFICATION_REPORT_V1_JSON_SCHEMA_GAPS:
        assert gap.rule in description, gap.key


def test_rendered_schema_is_deterministic_json_text() -> None:
    rendered = diagnostics.render_verification_report_v1_json_schema()

    assert rendered == diagnostics.render_verification_report_v1_json_schema()
    assert rendered.endswith("}\n")
    assert json.loads(rendered) == _generated_schema()


def test_committed_schema_matches_the_generated_schema() -> None:
    committed = diagnostics.committed_verification_report_v1_json_schema_path()

    assert committed.read_bytes() == (
        diagnostics.render_verification_report_v1_json_schema().encode("utf-8")
    )
    assert diagnostics.load_verification_report_v1_json_schema() == (
        diagnostics.verification_report_v1_json_schema()
    )
    diagnostics.assert_verification_report_v1_json_schema_current()


def test_committed_schema_lives_at_its_documented_path() -> None:
    committed = diagnostics.committed_verification_report_v1_json_schema_path()
    package_readme = (_TEST_PATHS.package / "README.md").read_text(encoding="utf-8")

    assert committed.resolve() == (
        (_TEST_PATHS.repository / PUBLISHED_SCHEMA_PATH).resolve()
    )
    assert committed.name == diagnostics.VERIFICATION_REPORT_V1_JSON_SCHEMA_ID
    assert f"`{PUBLISHED_SCHEMA_PATH}`" in package_readme


def test_the_largest_report_is_the_collectors_limit() -> None:
    """The collector takes a ``verification_report`` of at most 4 MiB, and
    the build verification command writes none larger (3.1 · 1)."""

    assert diagnostics.VERIFICATION_REPORT_MAX_BYTES == 4 * 1024 * 1024 == 4_194_304
