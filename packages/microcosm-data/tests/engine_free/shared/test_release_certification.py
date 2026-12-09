"""The shared certification record, ``release_certification.json``.

Certification writes one record of this kind for every US national, US
evidence and UK national build (tracker task 7b · 6). These tests hold the
composer and the shape check the release contract uses to the record's
fields, their order, and the one country part each record carries.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from microcosm.data import release_certification
from microcosm.data.build_checks import (
    ALLOW_INCOMPLETE_REFORM_VALIDATION,
    ALLOW_MISSING_STAGING,
)
from microcosm.data.release_certification import (
    RELEASE_CERTIFICATION_FILENAME,
    RELEASE_CERTIFICATION_KIND,
    RELEASE_CERTIFICATION_SCHEMA_VERSION,
    ReleaseCertificationError,
    compose_release_certification,
    release_certification_shape_failures,
)

#: The record's fields in the order the design gives them, before the
#: country part.
COMMON_FIELDS = [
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
]
EVIDENCE_FAILURE_OWNERS = {
    "standing_register": {
        "path": "packages/microcosm-build/src/microcosm/build/us_runtime/owners.json",
        "sha256": "7" * 64,
    },
    "per_run_file_sha256": None,
}
#: A US record's comparison: the build of the national release it was
#: compared with, and the scorecard in the release folder.
US_COMPARISON = {
    "reference": {
        "release": "microcosm-us-2024-national",
        "build": "populace-us-2024-spm-20260915",
        "selection": "current",
    },
    "report": {"filename": "us_certification_comparison.json", "sha256": "f" * 64},
}
#: The comparison's summary as US certification writes it: each build's
#: weighted loss and how many targets each fits more closely.
US_COMPARISON_SUMMARY = {
    "decision": "owner_decides_flip",
    "no_threshold_applied": True,
    "fiscal_weighted_loss": {
        "incumbent": 0.25,
        "candidate": 0.2,
        "candidate_minus_incumbent": -0.05,
    },
    "target_count": 4,
    "candidate_lower_count": 2,
    "equal_count": 1,
    "incumbent_lower_count": 1,
}


def _us_inputs(**overrides: object) -> dict:
    """The composer's inputs for a certified US national build."""

    inputs: dict = {
        "country": "us",
        "release": "microcosm-us-2024-national",
        "build": "populace-us-2024-9f1260b-20260611",
        "tier": "certified",
        # Given out of order: the composer writes the design's order.
        "dataset": {
            "size_bytes": 2048,
            "sha256": "1" * 64,
            "filename": "microcosm_us_2024.h5",
        },
        "code": {
            "repository": "PolicyEngine/microcosm",
            "git_commit": "2" * 40,
            "git_dirty": False,
        },
        "build_commit": "3" * 40,
        "changed_since_build": ("tools/build_us_fiscal_refresh_release.py",),
        "build_record": {"sha256": "4" * 64},
        "checks": {
            "reform_coverage_smoke": {
                "filename": "reform_coverage_smoke.json",
                "sha256": "5" * 64,
            }
        },
        "reform_validation": {"filename": "reform_validation.json", "sha256": "6" * 64},
        "comparison": None,
        "us": {"evidence_failure_owners": None, "comparison_summary": None},
    }
    inputs.update(overrides)
    return inputs


def _uk_part() -> dict:
    return {
        "candidate_name": "microcosm_uk_2024_25",
        "parent_spine": {"sha256": "8" * 64},
        "since_baseline": {"baseline": "microcosm-uk-2024-25-national@older"},
        "parts": {"spine": {}, "calibration_seam": {}, "release_cut": {}},
        "spec": {"spec_fingerprint": "9" * 64},
        "doctrine": {"payload": {}, "overrides": {}},
        "diagnostics_sha256": "a" * 64,
        "score_evaluation": {"passed": True},
        "exclusions_evaluated_on": "2026-12-07",
    }


def _uk_inputs(**overrides: object) -> dict:
    """The composer's inputs for a certified UK national build."""

    inputs = _us_inputs(
        country="uk",
        release="microcosm-uk-2024-25-national",
        build="uk-frs-calibration-attempt-20261207T000000Z-deadbeef",
        dataset={
            "filename": "microcosm_uk_2024_25.h5",
            "sha256": "1" * 64,
            "size_bytes": 4096,
        },
        checks={
            "spine": {"filename": "spine_gates.json", "sha256": "b" * 64},
            "calibration_seam": {"filename": "terminal_gates.json", "sha256": "c" * 64},
            "release_cut": {"filename": "release_cut_gates.json", "sha256": "d" * 64},
        },
        reform_validation=None,
        comparison={
            "reference": {"release": "microcosm-uk-2024-25-national"},
            "report": {"filename": "score_vs_reference.json", "sha256": "e" * 64},
        },
        uk=_uk_part(),
    )
    inputs.pop("us")
    inputs.update(overrides)
    return inputs


def test_the_record_is_named_and_versioned() -> None:
    assert RELEASE_CERTIFICATION_FILENAME == "release_certification.json"
    assert RELEASE_CERTIFICATION_KIND == "microcosm_release_certification"
    assert RELEASE_CERTIFICATION_SCHEMA_VERSION == 1


def test_a_us_record_carries_the_common_fields_in_order_then_the_us_part() -> None:
    record = compose_release_certification(**_us_inputs())

    assert list(record) == [*COMMON_FIELDS, "us"]
    assert record["schema_version"] == 1
    assert record["kind"] == "microcosm_release_certification"
    assert record["certified"] is True
    assert record["overrides"] == []
    assert list(record["dataset"]) == ["filename", "sha256", "size_bytes"]
    assert record["changed_since_build"] == ["tools/build_us_fiscal_refresh_release.py"]
    assert record["us"] == {
        "evidence_failure_owners": None,
        "comparison_summary": None,
    }
    assert release_certification_shape_failures(record) == []


def test_a_uk_record_carries_the_uk_part() -> None:
    record = compose_release_certification(**_uk_inputs())

    assert list(record) == [*COMMON_FIELDS, "uk"]
    assert list(record["uk"]) == list(_uk_part())
    assert release_certification_shape_failures(record) == []


def test_an_evidence_tier_us_record_names_the_failure_owners() -> None:
    record = compose_release_certification(
        **_us_inputs(
            release="microcosm-us-2024-evidence",
            tier="evidence",
            us={
                "evidence_failure_owners": EVIDENCE_FAILURE_OWNERS,
                "comparison_summary": None,
            },
        )
    )

    assert record["tier"] == "evidence"
    assert record["us"]["evidence_failure_owners"] == EVIDENCE_FAILURE_OWNERS


def test_a_us_record_that_names_a_comparison_carries_its_summary() -> None:
    """The US part keeps the comparison's summary, which both US manifests'
    certification block recorded before the shared record (microcosm#1889)."""
    record = compose_release_certification(**_us_inputs())
    compared = {
        **record,
        "comparison": US_COMPARISON,
        "us": {
            "evidence_failure_owners": None,
            "comparison_summary": US_COMPARISON_SUMMARY,
        },
    }

    assert release_certification.RELEASE_CERTIFICATION_COUNTRY_PART_FIELDS["us"] == (
        "evidence_failure_owners",
        "comparison_summary",
    )
    assert release_certification_shape_failures(compared) == []


@pytest.mark.parametrize(
    ("comparison", "summary", "message"),
    [
        pytest.param(
            None,
            US_COMPARISON_SUMMARY,
            "us.comparison_summary must be null when the record names no comparison",
            id="summary-without-comparison",
        ),
        pytest.param(
            US_COMPARISON,
            None,
            "us.comparison_summary must be the comparison's summary, an object, "
            "when the record names a comparison",
            id="comparison-without-summary",
        ),
        pytest.param(
            US_COMPARISON,
            ["owner_decides_flip"],
            "us.comparison_summary must be the comparison's summary, an object, "
            "when the record names a comparison",
            id="summary-not-an-object",
        ),
    ],
)
def test_a_us_record_carries_a_comparison_summary_exactly_with_a_comparison(
    comparison: dict | None, summary: object, message: str
) -> None:
    record = compose_release_certification(**_us_inputs())

    failures = release_certification_shape_failures(
        {
            **record,
            "comparison": comparison,
            "us": {"evidence_failure_owners": None, "comparison_summary": summary},
        }
    )

    assert any(message in failure for failure in failures), failures


def test_the_record_is_written_as_plain_json() -> None:
    record = compose_release_certification(
        **_us_inputs(overrides=(ALLOW_MISSING_STAGING,))
    )

    assert json.loads(json.dumps(record)) == record
    assert record["overrides"] == [ALLOW_MISSING_STAGING]


def test_each_country_s_overrides_are_options_of_the_build_checks() -> None:
    """The record lists the options of microcosm.data.build_checks that
    certification was given; it cannot import that module, which imports the
    release contract, which imports the record's module. A UK certification
    takes only the staging option: its build checks run no reform validation.
    """
    assert "RELEASE_CERTIFICATION_OVERRIDES" in release_certification.__all__
    assert release_certification.RELEASE_CERTIFICATION_OVERRIDES == {
        "us": (ALLOW_INCOMPLETE_REFORM_VALIDATION, ALLOW_MISSING_STAGING),
        "uk": (ALLOW_MISSING_STAGING,),
    }


def test_the_composer_lists_the_overrides_in_the_build_checks_order() -> None:
    """The composer lists the options it is given in the order the build
    manifest's build_checks record lists them, whatever order they came in."""
    record = compose_release_certification(
        **_us_inputs(
            overrides=(ALLOW_MISSING_STAGING, ALLOW_INCOMPLETE_REFORM_VALIDATION)
        )
    )

    assert record["overrides"] == [
        ALLOW_INCOMPLETE_REFORM_VALIDATION,
        ALLOW_MISSING_STAGING,
    ]


def test_the_shape_check_refuses_overrides_out_of_order() -> None:
    record = compose_release_certification(**_us_inputs())

    failures = release_certification_shape_failures(
        {
            **record,
            "overrides": [ALLOW_MISSING_STAGING, ALLOW_INCOMPLETE_REFORM_VALIDATION],
        }
    )

    assert any("overrides must be" in failure for failure in failures), failures


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"us": None}, "missing ['us']"),
        ({"uk": _uk_part()}, "unexpected ['uk']"),
        ({"country": "be"}, "country must be one of"),
        ({"tier": "draft"}, "tier must be one of"),
        ({"build": "populace/us"}, "build must be"),
        ({"release": ""}, "release must be"),
        (
            {"dataset": {"filename": "a/b.h5", "sha256": "1" * 64, "size_bytes": 1}},
            "dataset must carry",
        ),
        (
            {"dataset": {"filename": "b.h5", "sha256": "1" * 64, "size_bytes": True}},
            "dataset must carry",
        ),
        (
            {
                "code": {
                    "repository": "PolicyEngine/microcosm",
                    "git_commit": "2" * 40,
                    "git_dirty": True,
                }
            },
            "code.git_dirty must be false",
        ),
        ({"build_commit": "abc"}, "build_commit must be"),
        ({"changed_since_build": "tools/x.py"}, "changed_since_build must be"),
        ({"build_record": {"sha256": "x"}}, "build_record must carry"),
        ({"checks": {"smoke": {"filename": "smoke.json"}}}, "checks.smoke must carry"),
        ({"reform_validation": {"sha256": "6" * 64}}, "reform_validation must"),
        ({"comparison": {"report": None}}, "comparison must"),
        ({"overrides": ["--x", "--x"]}, "overrides must be"),
        (
            {
                "us": {
                    "evidence_failure_owners": EVIDENCE_FAILURE_OWNERS,
                    "comparison_summary": None,
                }
            },
            "us.evidence_failure_owners must be null at the certified tier",
        ),
        (
            {"tier": "evidence"},
            "us.evidence_failure_owners must name the failure owners",
        ),
        ({"build_record": {"sha256": Path("x")}}, "must be plain JSON"),
        pytest.param(
            {"overrides": ["--allow-x"]}, "overrides must be", id="unknown-override"
        ),
    ],
)
def test_the_composer_refuses_a_malformed_us_record(change: dict, message: str) -> None:
    with pytest.raises(ReleaseCertificationError) as refusal:
        compose_release_certification(**_us_inputs(**change))

    assert any(message in failure for failure in refusal.value.failures), (
        refusal.value.failures
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"tier": "evidence"}, "tier must be 'certified' for a UK build"),
        ({"us": {"evidence_failure_owners": None}}, "unexpected ['us']"),
        ({"uk": {**_uk_part(), "diagnostics_sha256": "x"}}, "uk.diagnostics_sha256"),
        (
            {"uk": {key: value for key, value in _uk_part().items() if key != "spec"}},
            "uk must carry exactly",
        ),
        ({"uk": {**_uk_part(), "score_evaluation": None}}, "uk.score_evaluation"),
        pytest.param(
            {"overrides": [ALLOW_INCOMPLETE_REFORM_VALIDATION]},
            "overrides must be",
            id="reform-validation-override",
        ),
    ],
)
def test_the_composer_refuses_a_malformed_uk_record(change: dict, message: str) -> None:
    with pytest.raises(ReleaseCertificationError) as refusal:
        compose_release_certification(**_uk_inputs(**change))

    assert any(message in failure for failure in refusal.value.failures), (
        refusal.value.failures
    )


def test_the_shape_check_refuses_a_record_of_another_kind_or_schema() -> None:
    record = compose_release_certification(**_us_inputs())

    for field, value, message in (
        ("kind", "uk_release_certification", "kind must be"),
        ("schema_version", 1.0, "schema_version must be the integer 1"),
        ("certified", False, "certified must be true"),
    ):
        failures = release_certification_shape_failures({**record, field: value})
        assert any(message in failure for failure in failures), (field, failures)
    assert release_certification_shape_failures([record]) == [
        "release_certification.json must be a JSON object."
    ]
    assert all(
        failure.startswith("release_certification.json ")
        for failure in release_certification_shape_failures({**record, "tier": "x"})
    )
