"""The check results model and the JSON Schema generated from it.

The pydantic models stay the authority. These tests hold the committed schema
equal to what the models generate, check each release's fixture against the
models and the committed schema, pin what both refuse, and keep the schema's
list of rules it doesn't express complete: every validator in the model tree
is listed, with a document the schema accepts and the models refuse.
"""

from __future__ import annotations

import copy
import importlib.util
import json
from collections.abc import Callable
from functools import cache
from pathlib import Path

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
FIXTURES = _TEST_PATHS.tests / "fixtures" / "check_results"
DRAFT_2020_12 = "https://json-schema.org/draft/2020-12/schema"
#: The documented location consumers that don't install the package read.
PUBLISHED_SCHEMA_PATH = (
    "packages/microcosm-diagnostics/src/microcosm/diagnostics/schemas/"
    "check_results.v1.schema.json"
)
#: Each release's parts, in the order of the country's checks.json.
RELEASE_PARTS = {
    "microcosm-us-2024-national": ("base", "pool", "national"),
    "microcosm-us-2024-local": ("local",),
    "microcosm-uk-2024-25-national": (
        "spine",
        "calibration",
        "national",
        "national_release",
    ),
    "microcosm-uk-2024-25-dense": (
        "calibration",
        "national",
        "local",
        "local_diagnostic",
        "local_release",
    ),
}

US_NATIONAL = "microcosm-us-2024-national"
US_LOCAL = "microcosm-us-2024-local"
UK_NATIONAL = "microcosm-uk-2024-25-national"
UK_LOCAL = "microcosm-uk-2024-25-dense"

# Paths into the fixtures. US national: the base part's waived failure, its
# not_applicable entry and a passed outcome; the sample national part and its
# failure let through as size dependent. US local: its first stage, decided by
# its own call; the first of finalize's stages, which local.finalize decides;
# the failure of a diagnostic entry; and local.finalize, which holds no entry.
# UK local-area: the local part's failed stage and its blocking entry, which
# stopped the part's run (2.1 · 2).
BASE = ("parts", 0)
BASE_PASSED = (*BASE, "stages", 0, "outcomes", 0)
BASE_WAIVED = (*BASE, "stages", 4, "outcomes", 0)
BASE_NOT_APPLICABLE = (*BASE, "stages", 4, "outcomes", 1)
POOL_PASSED = ("parts", 1, "stages", 0, "outcomes", 0)
NATIONAL = ("parts", 2)
NATIONAL_EVIDENCE_ABSENT = (*NATIONAL, "stages", 0, "outcomes", 0)
NATIONAL_LET_THROUGH = (*NATIONAL, "stages", 2, "outcomes", 0)
LOCAL = ("parts", 0)
LOCAL_FIRST_STAGE = (*LOCAL, "stages", 0)
LOCAL_WAITING_STAGE = (*LOCAL, "stages", 2)
LOCAL_DIAGNOSTIC_FAILURE = (*LOCAL, "stages", 4, "outcomes", 0)
DENSE_LOCAL = ("parts", 2)
DENSE_FAILED_STAGE = (*DENSE_LOCAL, "stages", 0)
DENSE_BLOCKING = (*DENSE_FAILED_STAGE, "outcomes", 2)

DocumentBuilder = Callable[[], dict]


@cache
def _fixture_text(release: str) -> str:
    return (FIXTURES / f"{release}.json").read_text(encoding="utf-8")


def _fixture(release: str) -> dict:
    """A fresh copy per test, so no test can change another's document."""

    return load_strict_json(_fixture_text(release))


def _document(release: str, mutation: DocumentMutation | None) -> dict:
    document = _fixture(release)
    if mutation is not None:
        mutation(document)
    return document


@cache
def _generated_schema_text() -> str:
    return json.dumps(diagnostics.check_results_v1_json_schema())


def _generated_schema() -> dict:
    return json.loads(_generated_schema_text())


def _unreached(entry: str, check: str, reason: str | None = None) -> dict:
    return {
        "entry": entry,
        "check": check,
        "criticality": "release_blocking",
        "status": "unreached",
        "blocking": False,
        "waived": False,
        "reduced_build_record": None,
        "reason": reason,
        "failures": [],
        "details": {},
        "evidence_sha256": None,
    }


def _fail(path: tuple[object, ...], *, blocking: bool) -> DocumentMutation:
    """Turn the passed outcome at ``path`` into a measured failure."""

    return all_of(
        set_value((*path, "status"), "failed"),
        set_value((*path, "failures"), ["The share is outside its band."]),
        set_value((*path, "blocking"), blocking),
    )


def _without_evidence(path: tuple[object, ...], *, blocking: bool) -> DocumentMutation:
    """Turn the passed outcome at ``path`` into one whose evidence is absent."""

    return all_of(
        set_value((*path, "status"), "evidence_absent"),
        set_value((*path, "reason"), "The build wrote no share table."),
        set_value((*path, "details"), {}),
        set_value((*path, "evidence_sha256"), None),
        set_value((*path, "blocking"), blocking),
    )


def _dense_local_in_report_mode(document: dict) -> None:
    """The UK local-area build's local part, run in report mode: its failed
    stage stopped nothing."""

    local = document["parts"][DENSE_LOCAL[1]]
    local["run"]["mode"] = "report"
    local["stopped_at"] = None


def _stopped_uk_national_part(document: dict) -> None:
    """The national part stopped at its preflight: the later stage is
    unreached."""

    national = document["parts"][2]
    preflight, end = national["stages"]
    _fail(("stages", 0, "outcomes", 0), blocking=True)(national)
    preflight["status"] = "failed"
    end["status"] = "unreached"
    end["outcomes"] = [
        _unreached(
            outcome["entry"],
            outcome["check"],
            "uk_release_input_coverage_manifest_current stopped the run first.",
        )
        for outcome in end["outcomes"]
    ]
    national["stopped_at"] = "national.preflight"


def _unreached_stage_with_not_applicable(document: dict) -> None:
    """The unreached stage holds an entry that doesn't apply to the run."""

    _stopped_uk_national_part(document)
    outcome = document["parts"][2]["stages"][1]["outcomes"][0]
    outcome["status"] = "not_applicable"
    outcome["reason"] = "The run has no administrative totals."


def _unreached_stage_without_evidence(document: dict) -> None:
    """A stopped release candidate's unreached stage also lacks an entry's
    evidence, which no call decided, so it doesn't block."""

    _stopped_uk_national_part(document)
    outcome = document["parts"][2]["stages"][1]["outcomes"][0]
    outcome["status"] = "evidence_absent"
    outcome["reason"] = "An earlier process saved no file."


def _stopped_by_absent_evidence(document: dict) -> None:
    """A release candidate whose first stage lacks an entry's evidence: its own
    call stopped the run, and no call reached the stages after it."""

    _without_evidence((*LOCAL_FIRST_STAGE, "outcomes", 0), blocking=True)(document)
    local = document["parts"][0]
    local["stages"][0]["status"] = "failed"
    for stage in local["stages"][1:]:
        stage["status"] = "unreached"
        stage["decided_at"] = None
        stage["outcomes"] = [
            {
                **_unreached(outcome["entry"], outcome["check"]),
                "criticality": outcome["criticality"],
            }
            for outcome in stage["outcomes"]
        ]
    local["stopped_at"] = "local.hours_materialize"


def _stopped_by_a_later_call(document: dict) -> None:
    """A stage that local.finalize's call decides failed: the run stopped at
    the stage whose call decided it."""

    _fail((*LOCAL_WAITING_STAGE, "outcomes", 0), blocking=True)(document)
    set_value((*LOCAL_WAITING_STAGE, "status"), "failed")(document)
    document["parts"][0]["stopped_at"] = "local.finalize"


def _pending_finalize_process(document: dict) -> None:
    """The file finalize's process would save before its last call: the
    stages that local.finalize decides are pending, local.finalize hasn't
    run, and the part isn't finished."""

    local = document["parts"][0]
    local["stages"] = local["stages"][:-1]
    for stage in local["stages"]:
        if stage["decided_at"] is not None:
            stage["status"] = "pending"
    local["finished"] = False


#: A pending stage whose failure will block once a later call decides it.
_pending_stage_that_would_block = all_of(
    _pending_finalize_process,
    _fail((*LOCAL_WAITING_STAGE, "outcomes", 0), blocking=True),
)


#: The file a process saves when its step ran no stage.
_unfinished_part_without_stages = all_of(
    set_value((*LOCAL, "stages"), []), set_value((*LOCAL, "finished"), False)
)


def _skipped_base(document: dict) -> None:
    """A base made with its checks skipped, under a national part that ran
    its own."""

    set_value((*BASE, "run", "mode"), "skip")(document)
    set_value((*BASE, "stages"), [])(document)


def _unreached_last_stage(document: dict) -> None:
    """The last stage is unreached, though no stage stopped the run."""

    last_stage = document["parts"][0]["stages"][-1]
    last_stage["status"] = "unreached"
    last_stage["outcomes"] = [
        _unreached(outcome["entry"], outcome["check"])
        for outcome in last_stage["outcomes"]
    ]


def _unreached_last_outcome(document: dict) -> None:
    """One outcome of a decided stage is unreached, though no stage stopped
    the run."""

    outcomes = document["parts"][0]["stages"][4]["outcomes"]
    outcomes[-1] = _unreached(outcomes[-1]["entry"], outcomes[-1]["check"])


def _waived_and_let_through(document: dict) -> None:
    """A size-dependent failure the run also waives."""

    set_value((*NATIONAL, "run", "waivers"), {"us_national_casualty_loss": ["--x"]})(
        document
    )
    set_value((*NATIONAL_LET_THROUGH, "waived"), True)(document)


VALID_VARIANTS = [
    pytest.param(UK_NATIONAL, _stopped_uk_national_part, id="stopped-with-unreached"),
    pytest.param(
        UK_NATIONAL,
        _unreached_stage_with_not_applicable,
        id="unreached-stage-with-not-applicable",
    ),
    pytest.param(
        UK_NATIONAL,
        _unreached_stage_without_evidence,
        id="unreached-stage-without-evidence",
    ),
    pytest.param(
        US_LOCAL, _stopped_by_absent_evidence, id="stopped-by-absent-evidence"
    ),
    pytest.param(US_LOCAL, _stopped_by_a_later_call, id="stopped-by-a-later-call"),
    pytest.param(US_LOCAL, _pending_finalize_process, id="pending-unfinished-part"),
    pytest.param(
        US_LOCAL, _pending_stage_that_would_block, id="pending-stage-that-would-block"
    ),
    pytest.param(
        US_LOCAL, _unfinished_part_without_stages, id="unfinished-part-without-stages"
    ),
    pytest.param(US_NATIONAL, _skipped_base, id="skipped-base-under-a-part-that-ran"),
    pytest.param(US_NATIONAL, _waived_and_let_through, id="waived-and-let-through"),
    pytest.param(
        US_NATIONAL,
        set_value((*NATIONAL, "run", "synthetic_smoke"), True),
        id="reduced-synthetic-smoke",
    ),
    pytest.param(
        US_NATIONAL,
        set_value(
            (*NATIONAL, "run", "reduced_build"),
            {"sample_fraction": 0.05, "household_cap": 20_000},
        ),
        id="sample-and-cap",
    ),
    pytest.param(
        US_NATIONAL,
        set_value(
            (*NATIONAL, "run", "reduced_build"),
            {"sample_fraction": None, "household_cap": 1},
        ),
        id="cap-only",
    ),
    pytest.param(
        US_LOCAL,
        set_value((*LOCAL, "stages", 1, "outcomes"), []),
        id="stage-without-entries",
    ),
]


def test_generated_schema_declares_draft_2020_12_and_passes_its_metaschema() -> None:
    schema = _generated_schema()

    assert schema["$schema"] == DRAFT_2020_12
    assert schema["$id"] == "check_results.v1.schema.json"
    assert schema["title"] == "Microcosm check results, schema 1"
    assert diagnostics.CHECK_RESULTS_V1_JSON_SCHEMA_ID == schema["$id"]
    Draft202012Validator.check_schema(schema)


def test_generated_schema_pins_version_and_kind_and_forbids_undeclared_fields() -> None:
    schema = _generated_schema()
    object_definitions = {
        name: definition
        for name, definition in schema["$defs"].items()
        if definition.get("type") == "object"
    }

    assert schema["properties"]["schema_version"]["const"] == 1
    assert schema["properties"]["kind"]["const"] == "microcosm_check_results"
    assert diagnostics.CHECK_RESULTS_SCHEMA_VERSION == 1
    assert diagnostics.CHECK_RESULTS_KIND == "microcosm_check_results"
    assert schema["additionalProperties"] is False
    assert {"EntryOutcomeV1", "PartResultV1", "ReducedBuildV1"} <= set(
        object_definitions
    )
    assert all(
        definition["additionalProperties"] is False
        for definition in object_definitions.values()
    )


def test_generated_schema_enumerates_the_shared_check_values() -> None:
    definitions = _generated_schema()["$defs"]
    outcome = definitions["EntryOutcomeV1"]["properties"]

    assert outcome["status"]["enum"] == list(diagnostics.CHECK_OUTCOME_STATUSES)
    assert outcome["criticality"]["enum"] == list(diagnostics.CHECK_CRITICALITIES)
    assert definitions["StageResultV1"]["properties"]["status"]["enum"] == list(
        diagnostics.CHECK_STAGE_STATUSES
    )
    assert definitions["ReducedBuildRecordV1"]["properties"]["classification"][
        "enum"
    ] == list(diagnostics.SIZE_DEPENDENCE_CLASSIFICATIONS)
    assert definitions["PartRunV1"]["properties"]["mode"]["enum"] == list(
        diagnostics.CHECK_GROUP_MODES
    )


def test_shared_check_values_are_the_designed_values_with_matching_sets() -> None:
    assert diagnostics.CHECK_OUTCOME_STATUSES == (
        "passed",
        "failed",
        "not_applicable",
        "evidence_absent",
        "unreached",
    )
    assert diagnostics.CHECK_STAGE_STATUSES == (
        "passed",
        "failed",
        "unreached",
        "pending",
    )
    assert diagnostics.CHECK_CRITICALITIES == ("release_blocking", "diagnostic")
    assert diagnostics.SIZE_DEPENDENCE_CLASSIFICATIONS == (
        "size_dependent",
        "unclear",
    )
    assert diagnostics.CHECK_FAIL_CLOSED_DETAIL_KEYS == (
        "evaluation_error",
        "evidence_error",
        "returned_type",
        "returned_gate",
    )
    assert diagnostics.CHECK_GROUP_MODES == ("enforce", "report", "skip")
    for values, value_set in (
        (diagnostics.CHECK_OUTCOME_STATUSES, diagnostics.CHECK_OUTCOME_STATUS_SET),
        (diagnostics.CHECK_STAGE_STATUSES, diagnostics.CHECK_STAGE_STATUS_SET),
        (diagnostics.CHECK_CRITICALITIES, diagnostics.CHECK_CRITICALITY_SET),
        (
            diagnostics.SIZE_DEPENDENCE_CLASSIFICATIONS,
            diagnostics.SIZE_DEPENDENCE_CLASSIFICATION_SET,
        ),
        (
            diagnostics.CHECK_FAIL_CLOSED_DETAIL_KEYS,
            diagnostics.CHECK_FAIL_CLOSED_DETAIL_KEY_SET,
        ),
        (diagnostics.CHECK_GROUP_MODES, diagnostics.CHECK_GROUP_MODE_SET),
    ):
        assert len(set(values)) == len(values)
        assert value_set == frozenset(values)


@pytest.mark.parametrize("release", sorted(RELEASE_PARTS))
def test_release_fixture_passes_the_models_and_the_committed_schema(
    release: str,
) -> None:
    document = _fixture(release)

    model = diagnostics.CheckResultsV1.model_validate(document)

    assert tuple(part.part for part in model.parts) == RELEASE_PARTS[release]
    assert committed_check_schema_errors(document) == []
    assert json.loads(model.model_dump_json()) == document


@pytest.mark.parametrize(("release", "mutation"), VALID_VARIANTS)
def test_models_and_schema_accept_each_valid_form(
    release: str, mutation: DocumentMutation
) -> None:
    document = _document(release, mutation)

    diagnostics.CheckResultsV1.model_validate(document)

    assert json_schema_errors(document, _generated_schema()) == []


@pytest.mark.parametrize(
    ("release", "mutation", "error_path"),
    [
        pytest.param(US_LOCAL, delete_value(("parts",)), "$", id="missing-parts"),
        pytest.param(
            US_LOCAL, set_value(("unexpected",), 1), "$", id="undeclared-field"
        ),
        pytest.param(
            US_LOCAL,
            set_value((*LOCAL_FIRST_STAGE, "outcomes", 0, "unexpected"), 1),
            "$.parts[0].stages[0].outcomes[0]",
            id="undeclared-outcome-field",
        ),
        pytest.param(
            US_LOCAL,
            set_value(("schema_version",), 2),
            "$.schema_version",
            id="schema-version-2",
        ),
        pytest.param(
            US_LOCAL,
            set_value(("kind",), "microcosm_gate_battery_report"),
            "$.kind",
            id="another-kind",
        ),
        pytest.param(US_LOCAL, set_value(("parts",), []), "$.parts", id="no-parts"),
        pytest.param(
            US_LOCAL,
            set_value((*LOCAL_FIRST_STAGE, "outcomes", 0, "status"), "skipped"),
            "$.parts[0].stages[0].outcomes[0].status",
            id="unknown-outcome-status",
        ),
        pytest.param(
            US_LOCAL,
            set_value((*LOCAL_FIRST_STAGE, "status"), "blocked"),
            "$.parts[0].stages[0].status",
            id="unknown-stage-status",
        ),
        pytest.param(
            US_LOCAL,
            set_value((*LOCAL_FIRST_STAGE, "outcomes", 0, "criticality"), "advisory"),
            "$.parts[0].stages[0].outcomes[0].criticality",
            id="unknown-criticality",
        ),
        pytest.param(
            US_NATIONAL,
            set_value(
                (*NATIONAL_LET_THROUGH, "reduced_build_record", "classification"),
                "size_independent",
            ),
            "$.parts[2].stages[2].outcomes[0].reduced_build_record.classification",
            id="unknown-size-dependence-class",
        ),
        pytest.param(
            US_NATIONAL,
            delete_value((*NATIONAL_LET_THROUGH, "reduced_build_record", "reason")),
            "$.parts[2].stages[2].outcomes[0].reduced_build_record",
            id="record-without-reason",
        ),
        pytest.param(
            US_NATIONAL,
            set_value((*NATIONAL, "run", "reduced_build", "sample_fraction"), 0),
            "$.parts[2].run.reduced_build.sample_fraction",
            id="zero-sample-fraction",
        ),
        pytest.param(
            US_NATIONAL,
            set_value((*NATIONAL, "run", "reduced_build", "sample_fraction"), 1.5),
            "$.parts[2].run.reduced_build.sample_fraction",
            id="sample-fraction-above-one",
        ),
        pytest.param(
            US_NATIONAL,
            set_value((*NATIONAL, "run", "reduced_build", "household_cap"), 0),
            "$.parts[2].run.reduced_build.household_cap",
            id="zero-household-cap",
        ),
        pytest.param(
            US_NATIONAL,
            set_value((*NATIONAL, "run", "reduced_build", "household_cap"), True),
            "$.parts[2].run.reduced_build.household_cap",
            id="boolean-household-cap",
        ),
        pytest.param(
            US_NATIONAL,
            delete_value((*NATIONAL, "run", "reduced_build", "household_cap")),
            "$.parts[2].run.reduced_build",
            id="reduction-without-both-keys",
        ),
        pytest.param(
            US_LOCAL,
            set_value((*LOCAL_FIRST_STAGE, "outcomes", 0, "blocking"), "false"),
            "$.parts[0].stages[0].outcomes[0].blocking",
            id="string-for-boolean",
        ),
        pytest.param(
            US_LOCAL,
            set_value((*LOCAL, "run", "mode"), "dry_run"),
            "$.parts[0].run.mode",
            id="unknown-mode",
        ),
        pytest.param(
            US_LOCAL,
            delete_value((*LOCAL, "run", "mode")),
            "$.parts[0].run",
            id="run-without-mode",
        ),
        pytest.param(
            US_NATIONAL,
            set_value((*BASE, "run", "conditions", "block_ladder_artifact"), "yes"),
            "$.parts[0].run.conditions.block_ladder_artifact",
            id="condition-that-is-not-a-boolean",
        ),
        pytest.param(
            US_NATIONAL,
            set_value((*BASE, "run", "waivers", "us_base_geography_ladder"), []),
            "$.parts[0].run.waivers.us_base_geography_ladder",
            id="waiver-without-options",
        ),
        pytest.param(
            US_LOCAL,
            set_value((*LOCAL, "checks_file", "sha256"), "A" * 64),
            "$.parts[0].checks_file.sha256",
            id="uppercase-digest",
        ),
        pytest.param(
            US_LOCAL,
            set_value((*LOCAL, "checks_file", "version"), 0),
            "$.parts[0].checks_file.version",
            id="zero-checks-file-version",
        ),
        pytest.param(
            US_LOCAL,
            set_value((*LOCAL_FIRST_STAGE, "outcomes", 0, "entry"), None),
            "$.parts[0].stages[0].outcomes[0].entry",
            id="null-for-required-text",
        ),
        pytest.param(
            US_LOCAL,
            set_value((*LOCAL_FIRST_STAGE, "outcomes", 0, "failures"), [1]),
            "$.parts[0].stages[0].outcomes[0].failures[0]",
            id="number-for-failure-text",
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
        diagnostics.CheckResultsV1.model_validate(document)


def test_generated_schema_and_models_reject_an_array_document() -> None:
    assert json_schema_errors([], _generated_schema())
    with pytest.raises(ValidationError):
        diagnostics.CheckResultsV1.model_validate([])


def _repeat_part(document: dict) -> None:
    document["parts"].append(copy.deepcopy(document["parts"][0]))


def _record_on_a_full_part(document: dict) -> None:
    record = document["parts"][2]["stages"][2]["outcomes"][0]["reduced_build_record"]
    _fail(POOL_PASSED, blocking=False)(document)
    set_value((*POOL_PASSED, "reduced_build_record"), record)(document)


_FAIL_CLOSED = {"evaluation_error": "ZeroDivisionError: division by zero"}

#: One or more documents per documented gap: the generated schema accepts
#: each, and the models refuse it with the given message.
GAP_CASES = [
    pytest.param(
        "finite-numbers",
        US_LOCAL,
        set_value(
            (*LOCAL_FIRST_STAGE, "outcomes", 0, "details", "share"), float("nan")
        ),
        "must be finite or null",
        id="finite-numbers-in-details",
    ),
    pytest.param(
        "strict-integers",
        US_LOCAL,
        set_value((*LOCAL, "checks_file", "version"), 1.0),
        "valid integer",
        id="strict-integers",
    ),
    pytest.param(
        "non-blank-text",
        US_LOCAL,
        set_value((*LOCAL, "part"), " "),
        "non-whitespace",
        id="non-blank-part",
    ),
    pytest.param(
        "non-blank-text",
        US_NATIONAL,
        set_value((*BASE, "run", "waivers", "us_base_geography_ladder"), [" "]),
        "non-whitespace",
        id="non-blank-waiver-option",
    ),
    pytest.param(
        "pattern-anchoring",
        US_LOCAL,
        set_value((*LOCAL, "run", "policy_sha256"), "a" * 64 + "\n"),
        "should match pattern",
        id="pattern-anchoring",
    ),
    pytest.param(
        "unique-names",
        US_LOCAL,
        _repeat_part,
        r"parts \['local'\] are repeated",
        id="repeated-part",
    ),
    pytest.param(
        "unique-names",
        US_LOCAL,
        set_value((*LOCAL, "stages", 1, "stage"), "local.hours_materialize"),
        r"stages \['local.hours_materialize'\] are repeated",
        id="repeated-stage",
    ),
    pytest.param(
        "unique-names",
        US_LOCAL,
        set_value(
            (*LOCAL_WAITING_STAGE, "outcomes", 0, "entry"), "us_local_hours_materialize"
        ),
        r"entries \['us_local_hours_materialize'\] are repeated",
        id="repeated-entry",
    ),
    pytest.param(
        "outcome-result",
        US_NATIONAL,
        set_value((*BASE_NOT_APPLICABLE, "reason"), None),
        "a not_applicable outcome needs a reason",
        id="not-applicable-without-reason",
    ),
    pytest.param(
        "outcome-result",
        US_NATIONAL,
        set_value((*NATIONAL_EVIDENCE_ABSENT, "reason"), None),
        "a evidence_absent outcome needs a reason",
        id="evidence-absent-without-reason",
    ),
    pytest.param(
        "outcome-result",
        US_NATIONAL,
        set_value((*NATIONAL_EVIDENCE_ABSENT, "failures"), ["Missing."]),
        "has no failures and no details",
        id="evidence-absent-with-failures",
    ),
    pytest.param(
        "outcome-result",
        UK_NATIONAL,
        all_of(
            _stopped_uk_national_part,
            set_value(("parts", 2, "stages", 1, "outcomes", 0, "details"), {"n": 1}),
        ),
        "has no failures and no details",
        id="unreached-with-details",
    ),
    pytest.param(
        "outcome-result",
        US_LOCAL,
        set_value((*LOCAL_FIRST_STAGE, "outcomes", 0, "failures"), ["Out of band."]),
        "a passed outcome has no failures",
        id="passed-with-failures",
    ),
    pytest.param(
        "outcome-result",
        US_NATIONAL,
        set_value((*NATIONAL_LET_THROUGH, "failures"), []),
        "a failed outcome names at least one failure",
        id="failed-without-failures",
    ),
    pytest.param(
        "blocking-outcome",
        US_LOCAL,
        set_value((*LOCAL_DIAGNOSTIC_FAILURE, "blocking"), True),
        "only a release_blocking outcome that failed or whose evidence is absent",
        id="diagnostic-outcome-blocks",
    ),
    pytest.param(
        "blocking-outcome",
        US_LOCAL,
        set_value((*LOCAL_FIRST_STAGE, "outcomes", 0, "blocking"), True),
        "only a release_blocking outcome that failed or whose evidence is absent",
        id="passed-outcome-blocks",
    ),
    pytest.param(
        "waived-outcome",
        US_LOCAL,
        set_value((*LOCAL_FIRST_STAGE, "outcomes", 0, "waived"), True),
        "waived excuse only a failure the check measured",
        id="waived-passed-outcome",
    ),
    pytest.param(
        "waived-outcome",
        US_NATIONAL,
        set_value((*BASE_WAIVED, "details"), _FAIL_CLOSED),
        "waived excuse only a failure the check measured",
        id="waived-failure-the-check-could-not-measure",
    ),
    pytest.param(
        "waived-outcome",
        US_NATIONAL,
        set_value((*BASE, "run", "waivers"), {}),
        r"entries \['us_base_geography_ladder'\] are marked waived",
        id="waived-entry-the-run-does-not-waive",
    ),
    pytest.param(
        "reduced-build-record",
        US_NATIONAL,
        all_of(
            set_value((*NATIONAL_LET_THROUGH, "status"), "passed"),
            set_value((*NATIONAL_LET_THROUGH, "failures"), []),
        ),
        "reduced_build_record excuse only a failure the check measured",
        id="record-on-a-passed-outcome",
    ),
    pytest.param(
        "reduced-build-record",
        US_NATIONAL,
        set_value((*NATIONAL_LET_THROUGH, "details"), _FAIL_CLOSED),
        "reduced_build_record excuse only a failure the check measured",
        id="record-on-a-failure-the-check-could-not-measure",
    ),
    pytest.param(
        "reduced-build-record",
        US_NATIONAL,
        _record_on_a_full_part,
        r"carry a reduced_build_record, but run.reduced_build is null",
        id="record-on-a-full-size-part",
    ),
    pytest.param(
        "reduced-build",
        US_NATIONAL,
        set_value(
            (*NATIONAL, "run", "reduced_build"),
            {"sample_fraction": None, "household_cap": None},
        ),
        "states a sample_fraction, a household_cap or both",
        id="reduction-of-nothing",
    ),
    pytest.param(
        "stage-status",
        US_LOCAL,
        all_of(
            _pending_finalize_process,
            set_value((*LOCAL_WAITING_STAGE, "decided_at"), None),
        ),
        "a pending stage names the stage that will decide it",
        id="pending-without-decided-at",
    ),
    pytest.param(
        "stage-status",
        US_LOCAL,
        set_value((*LOCAL_FIRST_STAGE, "status"), "failed"),
        "a failed stage has at least one blocking outcome",
        id="failed-stage-without-blocking-outcome",
    ),
    pytest.param(
        "stage-status",
        UK_LOCAL,
        all_of(
            _dense_local_in_report_mode,
            set_value((*DENSE_FAILED_STAGE, "status"), "passed"),
        ),
        "a passed stage has no blocking outcome",
        id="passed-stage-with-blocking-outcome",
    ),
    pytest.param(
        "stage-status",
        UK_NATIONAL,
        all_of(
            _stopped_uk_national_part,
            set_value(("parts", 2, "stages", 1, "decided_at"), "national.end"),
        ),
        "no call decided an unreached stage",
        id="unreached-stage-with-decided-at",
    ),
    pytest.param(
        "stage-status",
        US_LOCAL,
        set_value((*LOCAL_FIRST_STAGE, "status"), "unreached"),
        "an unreached stage holds only unreached, evidence_absent and",
        id="unreached-stage-with-evaluated-outcomes",
    ),
    pytest.param(
        "finished-part",
        US_LOCAL,
        set_value((*LOCAL_WAITING_STAGE, "status"), "pending"),
        "a finished part has no pending stage",
        id="finished-part-with-pending-stage",
    ),
    pytest.param(
        "finished-part",
        US_LOCAL,
        set_value((*LOCAL, "stages"), []),
        "a finished part has at least one stage",
        id="finished-part-without-stages",
    ),
    pytest.param(
        "finished-part",
        UK_LOCAL,
        all_of(_dense_local_in_report_mode, set_value((*DENSE_LOCAL, "stages"), [])),
        "a finished part has at least one stage",
        id="finished-part-in-report-mode-without-stages",
    ),
    pytest.param(
        "skipped-part",
        US_LOCAL,
        set_value((*LOCAL, "run", "mode"), "skip"),
        "a skipped part ran no check",
        id="skipped-part-with-stages",
    ),
    pytest.param(
        "skipped-part",
        US_NATIONAL,
        all_of(_skipped_base, set_value((*BASE, "finished"), False)),
        "a skipped part ran no check",
        id="skipped-part-not-finished",
    ),
    pytest.param(
        "skipped-part",
        US_NATIONAL,
        all_of(_skipped_base, set_value((*BASE, "stopped_at"), "base.location")),
        "a skipped part ran no check",
        id="skipped-part-that-stopped",
    ),
    pytest.param(
        "unreached-after-stop",
        US_LOCAL,
        _unreached_last_stage,
        r"\['local.finalize'\] hold unreached entries, but stopped_at is null",
        id="unreached-stage-on-a-run-that-did-not-stop",
    ),
    pytest.param(
        "unreached-after-stop",
        US_LOCAL,
        _unreached_last_outcome,
        r"\['local.district_ess_collapse'\] hold unreached entries, but stopped_at",
        id="unreached-outcome-on-a-run-that-did-not-stop",
    ),
    pytest.param(
        "release-candidate-outcomes",
        US_LOCAL,
        _without_evidence((*LOCAL_WAITING_STAGE, "outcomes", 0), blocking=False),
        r"\['us_local_puma_ladder'\] neither block a release candidate nor",
        id="absent-evidence-a-release-candidate-ignores",
    ),
    pytest.param(
        "release-candidate-outcomes",
        US_LOCAL,
        _fail((*LOCAL_WAITING_STAGE, "outcomes", 0), blocking=False),
        r"\['us_local_puma_ladder'\] neither block a release candidate nor",
        id="failure-a-release-candidate-ignores",
    ),
    pytest.param(
        "release-candidate-outcomes",
        UK_LOCAL,
        all_of(
            _dense_local_in_report_mode,
            set_value((*DENSE_FAILED_STAGE, "status"), "passed"),
            set_value((*DENSE_BLOCKING, "blocking"), False),
        ),
        r"\['uk_local_weight_ess'\] neither block a release candidate nor",
        id="failure-a-release-candidate-in-report-mode-ignores",
    ),
    pytest.param(
        "release-candidate-outcomes",
        US_LOCAL,
        all_of(
            _pending_finalize_process,
            _without_evidence((*LOCAL_WAITING_STAGE, "outcomes", 0), blocking=False),
        ),
        r"\['us_local_puma_ladder'\] neither block a release candidate nor",
        id="pending-absent-evidence-a-release-candidate-ignores",
    ),
    pytest.param(
        "stopped-at",
        US_LOCAL,
        set_value((*LOCAL, "stopped_at"), "local.finalize"),
        "names neither a failed stage nor the stage whose call decided one",
        id="stop-at-a-passed-stage",
    ),
    pytest.param(
        "stopped-at",
        UK_LOCAL,
        set_value((*DENSE_LOCAL, "run", "mode"), "report"),
        "only a run in enforce mode stops",
        id="stop-on-a-run-that-does-not-enforce",
    ),
    pytest.param(
        "stopped-at",
        UK_NATIONAL,
        all_of(_stopped_uk_national_part, set_value(("parts", 2, "finished"), False)),
        "a stopped part is finished",
        id="stopped-part-not-finished",
    ),
    pytest.param(
        "release-candidate-run",
        US_LOCAL,
        set_value((*LOCAL, "run", "synthetic_smoke"), True),
        "a synthetic smoke build cannot be a release candidate",
        id="synthetic-smoke-release-candidate",
    ),
    pytest.param(
        "release-candidate-run",
        US_NATIONAL,
        set_value((*NATIONAL, "run", "release_candidate"), True),
        "a reduced build cannot be a release candidate",
        id="reduced-release-candidate",
    ),
]


@pytest.mark.parametrize(("gap_key", "release", "mutation", "model_error"), GAP_CASES)
def test_generated_schema_accepts_documents_only_the_models_reject(
    gap_key: str,
    release: str,
    mutation: DocumentMutation,
    model_error: str,
) -> None:
    documented_keys = {gap.key for gap in diagnostics.CHECK_RESULTS_V1_JSON_SCHEMA_GAPS}
    document = _document(release, mutation)

    assert gap_key in documented_keys
    assert json_schema_errors(document, _generated_schema()) == []
    with pytest.raises(ValidationError, match=model_error):
        diagnostics.CheckResultsV1.model_validate(document)


def test_every_documented_gap_has_a_characterizing_document() -> None:
    documented_keys = [gap.key for gap in diagnostics.CHECK_RESULTS_V1_JSON_SCHEMA_GAPS]
    characterized_keys = {case.values[0] for case in GAP_CASES}

    assert len(documented_keys) == len(set(documented_keys))
    assert set(documented_keys) == characterized_keys


def test_every_model_validator_is_documented_as_a_schema_gap() -> None:
    model_validators = model_validator_names(
        diagnostics.CheckResultsV1.__pydantic_core_schema__
    )
    documented_validators = {
        validator
        for gap in diagnostics.CHECK_RESULTS_V1_JSON_SCHEMA_GAPS
        for validator in gap.validators
    }

    assert "PartResultV1.stop_names_a_failed_decision" in model_validators
    assert documented_validators == model_validators


def test_generated_schema_description_lists_every_gap() -> None:
    description = _generated_schema()["description"]

    assert "microcosm.diagnostics.CheckResultsV1" in description
    assert diagnostics.CHECK_SCHEMAS_V1_JSON_SCHEMA_LITERAL_NOTE in description
    for gap in diagnostics.CHECK_RESULTS_V1_JSON_SCHEMA_GAPS:
        assert gap.rule in description, gap.key


def test_generated_schema_requires_the_literal_values_the_writer_emits() -> None:
    document = _document(US_LOCAL, set_value(("schema_version",), True))

    errors = json_schema_errors(document, _generated_schema())
    model = diagnostics.CheckResultsV1.model_validate(document)
    rewritten = json.loads(model.model_dump_json())

    assert any(error.startswith("$.schema_version: ") for error in errors), errors
    assert json_schema_errors(rewritten, _generated_schema()) == []


def test_rendered_schema_is_deterministic_json_text() -> None:
    rendered = diagnostics.render_check_results_v1_json_schema()

    assert rendered == diagnostics.render_check_results_v1_json_schema()
    assert rendered.endswith("}\n")
    assert json.loads(rendered) == _generated_schema()
    assert list(json.loads(rendered))[:5] == [
        "$schema",
        "$id",
        "$comment",
        "title",
        "description",
    ]


def test_committed_schema_matches_the_generated_schema() -> None:
    committed = diagnostics.committed_check_results_v1_json_schema_path()

    assert committed.read_bytes() == (
        diagnostics.render_check_results_v1_json_schema().encode("utf-8")
    )
    assert diagnostics.load_check_results_v1_json_schema() == (
        diagnostics.check_results_v1_json_schema()
    )
    diagnostics.assert_check_results_v1_json_schema_current()


def test_committed_schema_lives_at_its_documented_path() -> None:
    committed = diagnostics.committed_check_results_v1_json_schema_path()
    package_readme = (_TEST_PATHS.package / "README.md").read_text(encoding="utf-8")

    assert committed.resolve() == (
        (_TEST_PATHS.repository / PUBLISHED_SCHEMA_PATH).resolve()
    )
    assert committed.name == diagnostics.CHECK_RESULTS_V1_JSON_SCHEMA_ID
    assert f"`{PUBLISHED_SCHEMA_PATH}`" in package_readme


def _load_generator_tool():
    path = _TEST_PATHS.repository / "tools" / "generate_check_results_json_schemas.py"
    spec = importlib.util.spec_from_file_location(
        "generate_check_results_json_schemas", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_generator_tool_writes_and_checks_both_committed_schemas(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tool = _load_generator_tool()
    committed = (
        diagnostics.committed_check_results_v1_json_schema_path(),
        diagnostics.committed_verification_report_v1_json_schema_path(),
    )

    assert tool.main(["--check"]) == 0
    assert tool.main(["--out-dir", str(tmp_path)]) == 0
    for committed_file in committed:
        assert (tmp_path / committed_file.name).read_bytes() == (
            committed_file.read_bytes()
        )

    (tmp_path / committed[1].name).write_text("{}\n", encoding="utf-8")
    assert tool.main(["--check", "--out-dir", str(tmp_path)]) == 1
    errors = capsys.readouterr().err
    assert "regenerate it with" in errors
    assert committed[1].name in errors
    assert committed[0].name not in errors
    with pytest.raises(ValueError, match="differs from the schema the models generate"):
        diagnostics.assert_verification_report_v1_json_schema_current(
            tmp_path / committed[1].name
        )
