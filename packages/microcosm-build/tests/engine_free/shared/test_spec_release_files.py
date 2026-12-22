"""The three release files a spec country's build adds (tracker 5b · 13).

BE's release contract requires ``source_coverage.json``, ``demographics.json``
and ``reform_validation.json`` beside the three base files. These tests hold
their contents to what BE's spec declares and what the build's calibration
diagnostics record, on fixture diagnostics; no build runs.
"""

from __future__ import annotations

import pytest

from microcosm.build.spec_release_files import (
    SPEC_RELEASE_FILES,
    ReferenceDocumentError,
    demographics_payload,
    reform_validation_payload,
    source_coverage_payload,
)
from microcosm.build.transport.compose import load_transport_spec
from microcosm.data import contract as contract_module
from test_support.microcosm_build.spec_release import (
    calibration_diagnostics,
    demography_estimate,
    demography_references,
    demography_target,
    with_calibrated_row,
)

#: The fields of ``demographics.json``: the US file's, plus the country, the
#: cells it sums and whether they were calibrated.
DEMOGRAPHICS_FIELDS = {
    "schema_version",
    "country",
    "period",
    "measure",
    "in_sample",
    "total_population",
    "benchmark_total_population",
    "benchmark_source",
    "age_bands",
    "cells",
}
#: The fields of ``source_coverage.json``: the US file's, plus the country.
SOURCE_COVERAGE_FIELDS = {
    "schema_version",
    "classification",
    "country",
    "source_contract",
    "gate",
    "coverage_summary",
    "hard_target_families",
    "validation_only_families",
    "source_gap_families",
    "active_target_aliases",
    "active_target_families",
    "missing_hard_targets",
    "reviewed_exclusions",
    "validation_only_activated",
}


@pytest.fixture(scope="module")
def be_spec() -> dict:
    return load_transport_spec("be")


def _source_coverage(be_spec: dict, diagnostics: dict) -> dict:
    resources = be_spec["resources"]
    return source_coverage_payload(
        country="be",
        target_references=resources["target_references"],
        holdout_references=resources["holdout_references"],
        diagnostic_references=resources["diagnostic_references"],
        diagnostics=diagnostics,
        source_contract={"chronicle_commit": "a" * 40},
    )


def test_demographics_reports_each_demography_cell_from_the_calibration_rows(
    be_spec: dict,
) -> None:
    references = demography_references("be")
    payload = demographics_payload(
        country="be",
        target_references=be_spec["resources"]["target_references"],
        diagnostics=calibration_diagnostics("be"),
        period=2026,
    )

    assert DEMOGRAPHICS_FIELDS <= set(payload)
    assert payload["schema_version"] == 1
    assert (payload["country"], payload["period"]) == ("be", 2026)
    assert payload["measure"] == "person_weight"
    # BE calibrates its demography, so the cells' fit is in-sample.
    assert payload["in_sample"] is True
    assert "Statbel" in payload["benchmark_source"]
    cells = payload["cells"]
    assert [cell["target"] for cell in cells] == [ref["name"] for ref in references]
    first, selector = cells[0], references[0]["ledger_selector"]
    assert first["geography_level"] == selector["geography_level"]
    assert first["geography_id"] == selector["geography_id"]
    assert first["dimensions"] == selector["dimension_values"]
    assert first["population"] == pytest.approx(demography_estimate(0))
    assert first["benchmark"] == pytest.approx(demography_target(0))
    assert first["relative_error"] == pytest.approx(0.01)
    populations = [demography_estimate(index) for index in range(len(references))]
    benchmarks = [demography_target(index) for index in range(len(references))]
    assert payload["total_population"] == pytest.approx(sum(populations))
    assert payload["benchmark_total_population"] == pytest.approx(sum(benchmarks))


def test_demographics_sums_the_cells_into_age_bands_in_spec_order(
    be_spec: dict,
) -> None:
    references = demography_references("be")
    payload = demographics_payload(
        country="be",
        target_references=be_spec["resources"]["target_references"],
        diagnostics=calibration_diagnostics("be"),
        period=2026,
    )

    assert DEMOGRAPHICS_FIELDS <= set(payload)
    bands: dict[str, list[int]] = {}
    for index, reference in enumerate(references):
        band = reference["ledger_selector"]["dimension_values"]["person.age_band"]
        bands.setdefault(band, []).append(index)
    rows = payload["age_bands"]
    assert [row["label"] for row in rows] == list(bands)
    for row in rows:
        indexes = bands[row["label"]]
        assert row["population"] == pytest.approx(
            sum(demography_estimate(index) for index in indexes)
        )
        assert row["benchmark"] == pytest.approx(
            sum(demography_target(index) for index in indexes)
        )
    assert sum(row["share"] for row in rows) == pytest.approx(1.0)
    assert sum(row["benchmark_share"] for row in rows) == pytest.approx(1.0)


def test_demographics_leaves_a_cell_the_build_did_not_calibrate_unmeasured(
    be_spec: dict,
) -> None:
    omitted = demography_references("be")[0]["name"]
    payload = demographics_payload(
        country="be",
        target_references=be_spec["resources"]["target_references"],
        diagnostics=calibration_diagnostics("be", omit=[omitted]),
        period=2026,
    )

    assert DEMOGRAPHICS_FIELDS <= set(payload)
    (cell,) = [cell for cell in payload["cells"] if cell["target"] == omitted]
    assert (cell["population"], cell["benchmark"], cell["relative_error"]) == (
        None,
        None,
        None,
    )
    # Without every cell the totals are unknown, not a partial sum.
    assert payload["total_population"] is None
    assert payload["benchmark_total_population"] is None


def test_source_coverage_lists_the_spec_families_by_role(be_spec: dict) -> None:
    payload = _source_coverage(be_spec, calibration_diagnostics("be"))

    assert SOURCE_COVERAGE_FIELDS <= set(payload)
    assert payload["schema_version"] == 1
    assert payload["classification"] == "release_gate"
    assert payload["country"] == "be"
    assert payload["source_contract"]["name"] == "be_source_coverage"
    assert payload["source_contract"]["chronicle_commit"] == "a" * 40
    assert payload["gate"] == {
        "name": "be_source_coverage",
        "passed": True,
        "failures": [],
    }
    # Active calibration families are hard targets; families whose
    # references are all parked are source gaps; held-out and diagnostic
    # families are validation-only.
    assert set(payload["hard_target_families"]) == {"statbel.demography"}
    assert set(payload["source_gap_families"]) == {
        "fpb.benefit_expenditure",
        "onem.caseloads",
        "statbel.fiscal_income",
        "statbel.income_tax",
    }
    assert set(payload["validation_only_families"]) == {
        "eurostat.household_accounts",
        "eurostat.income_tax",
        "fpb.household_account",
        "fpb.self_employment",
        "nbb.national_accounts",
        "onss.employment",
        "onss.social_security",
        "onss.wages",
    }
    demography = payload["hard_target_families"]["statbel.demography"]
    assert set(demography["package_aliases"]) == {
        reference["name"] for reference in demography_references("be")
    }
    assert payload["missing_hard_targets"] == []


def test_source_coverage_fails_when_the_build_left_out_an_active_reference(
    be_spec: dict,
) -> None:
    omitted = demography_references("be")[3]["name"]
    payload = _source_coverage(be_spec, calibration_diagnostics("be", omit=[omitted]))

    assert SOURCE_COVERAGE_FIELDS <= set(payload)
    assert payload["gate"]["passed"] is False
    assert payload["missing_hard_targets"] == [omitted]


@pytest.mark.parametrize(
    "name",
    [
        "eurostat_d51a_c1_individual_income_tax",
        "onss_worker_personal_contributions",
        "fpb_net_mixed_income",
        "nbb_household_gross_disposable_income",
        "eurostat_household_social_benefits_received",
    ],
)
def test_source_coverage_fails_when_the_build_calibrated_a_held_out_reference(
    be_spec: dict, name: str
) -> None:
    (holdout,) = (
        row
        for row in be_spec["resources"]["holdout_references"]["target_references"]
        if row["name"] == name
    )
    diagnostics = calibration_diagnostics("be")
    row = dict(diagnostics["targets"][0])
    row["name"], row["target_name"] = f"{holdout['name']}@2026", holdout["name"]
    diagnostics["targets"].append(row)

    payload = _source_coverage(be_spec, diagnostics)

    assert SOURCE_COVERAGE_FIELDS <= set(payload)
    assert payload["gate"]["passed"] is False
    assert holdout["category_id"] in payload["validation_only_activated"]


def _with_wages_calibrated(diagnostics: dict) -> dict:
    """The diagnostics of a build that also calibrated the gross-wage diagnostic."""
    return with_calibrated_row(diagnostics, "fpb_gross_wages_and_salaries")


def test_source_coverage_fails_when_the_build_calibrated_a_diagnostic(
    be_spec: dict,
) -> None:
    diagnostics = calibration_diagnostics("be", period=2025)
    assert len(diagnostics["targets"]) == 18
    assert _source_coverage(be_spec, diagnostics)["gate"]["passed"] is True

    payload = _source_coverage(be_spec, _with_wages_calibrated(diagnostics))

    assert payload["gate"]["passed"] is False
    assert payload["missing_hard_targets"] == []
    assert payload["validation_only_activated"] == ["fpb.household_account"]


@pytest.mark.parametrize("family", ["statbel.demography", "onss.social_security"])
def test_a_diagnostic_family_sharing_another_familys_id_is_its_own(
    be_spec: dict, family: str
) -> None:
    # The first ID is a target family's, the second a held-out one's.
    resources = be_spec["resources"]
    document = resources["diagnostic_references"]
    (row,) = (
        row
        for row in document["target_references"]
        if row["name"] == "fpb_gross_wages_and_salaries"
    )
    shared = {
        **document,
        "hierarchy": {**document["hierarchy"], "categories": {family: {}}},
        "target_references": [{**row, "category_id": family}],
    }
    spec, without = (
        {**be_spec, "resources": {**resources, "diagnostic_references": references}}
        for references in (shared, None)
    )
    diagnostics = calibration_diagnostics("be")
    expected = _source_coverage(without, diagnostics)

    payload = _source_coverage(spec, diagnostics)

    own = payload["validation_only_families"].pop(f"{family}.diagnostic")
    assert own["package_aliases"] == ["fpb_gross_wages_and_salaries"]
    for role in ("hard_target_families", "validation_only_families"):
        assert payload[role] == expected[role]
    assert payload["gate"]["passed"] is True

    fitted = _source_coverage(spec, _with_wages_calibrated(diagnostics))
    assert fitted["gate"]["passed"] is False
    assert fitted["validation_only_activated"] == [f"{family}.diagnostic"]


@pytest.mark.parametrize(
    "document",
    [
        [],
        {},
        {"target_references": None},
        {"target_references": []},
        {"target_references": {"name": "x"}},
        {"target_references": ["fpb_gross_wages_and_salaries"]},
        {"target_references": [{"family": "wages"}]},
        {"target_references": [{"name": ""}]},
        {"target_references": [{"name": "   "}]},
    ],
)
def test_source_coverage_refuses_diagnostics_it_cannot_read(
    be_spec: dict, document: object
) -> None:
    spec = {
        **be_spec,
        "resources": {**be_spec["resources"], "diagnostic_references": document},
    }
    with pytest.raises(ReferenceDocumentError, match="diagnostic_references.json"):
        _source_coverage(spec, calibration_diagnostics("be"))


def test_source_coverage_refuses_rows_filed_under_another_key(be_spec: dict) -> None:
    # NZ's income diagnostics have this shape. Read as they are, the check would
    # find no row to protect.
    document = load_transport_spec("nz")["resources"]["income_diagnostic_references"]
    assert document["diagnostic_references"] and "target_references" not in document
    spec = {
        **be_spec,
        "resources": {**be_spec["resources"], "diagnostic_references": document},
    }
    with pytest.raises(
        ReferenceDocumentError, match="non-empty target_references list"
    ):
        _source_coverage(spec, calibration_diagnostics("be"))


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("target_references", "holdout_references"),
        ("target_references", "diagnostic_references"),
        ("holdout_references", "diagnostic_references"),
    ],
)
def test_source_coverage_refuses_a_name_in_two_files(
    be_spec: dict, first: str, second: str
) -> None:
    resources = be_spec["resources"]
    name = resources[first]["target_references"][0]["name"]
    rows = resources[second]["target_references"]
    repeated = {
        **resources[second],
        "target_references": [*rows, {**rows[0], "name": name}],
    }
    spec = {**be_spec, "resources": {**resources, second: repeated}}
    with pytest.raises(
        ReferenceDocumentError,
        match=rf"{name}' is in both {first}.json and {second}.json",
    ):
        _source_coverage(spec, calibration_diagnostics("be"))


def test_source_coverage_leaves_out_nz_income_diagnostics() -> None:
    # NZ keeps diagnostics in a file of another name, which the check doesn't read.
    resources = load_transport_spec("nz")["resources"]
    assert "diagnostic_references" not in resources
    unread = {
        row["name"]
        for row in resources["income_diagnostic_references"]["diagnostic_references"]
    }
    targets, holdouts = (
        {row["name"] for row in resources[name]["target_references"]}
        for name in ("target_references", "holdout_references")
    )
    active = [
        row["name"]
        for row in resources["target_references"]["target_references"]
        if row.get("metadata", {}).get("activation_status", "") in ("", "active")
    ]

    payload = source_coverage_payload(
        country="nz",
        target_references=resources["target_references"],
        holdout_references=resources["holdout_references"],
        diagnostic_references=resources.get("diagnostic_references"),
        diagnostics={"targets": [{"name": name} for name in active]},
        source_contract={},
    )

    assert payload["gate"]["passed"] is True
    validated = {
        name
        for family in payload["validation_only_families"].values()
        for name in family["package_aliases"]
    }
    assert validated == holdouts
    assert not unread & (validated | set(payload["active_target_aliases"]))
    assert not unread & (targets | holdouts)


def test_source_coverage_without_diagnostic_references_is_unchanged() -> None:
    # Every field and value of the file for a spec with no diagnostics document.
    payload = source_coverage_payload(
        country="xx",
        target_references={
            "target_references": [
                {"name": "people", "family": "demography"},
                {
                    "name": "tax",
                    "family": "income_tax",
                    "metadata": {"activation_status": "waits"},
                },
            ]
        },
        holdout_references={
            "target_references": [{"name": "older_people", "family": "demography"}]
        },
        diagnostics={"targets": [{"name": "people@2025"}]},
        source_contract={"resources": {"target_references": "a" * 64}},
    )

    assert payload == {
        "schema_version": 1,
        "classification": "release_gate",
        "country": "xx",
        "source_contract": {
            "name": "xx_source_coverage",
            "country": "xx",
            "resources": {"target_references": "a" * 64},
        },
        "gate": {"name": "xx_source_coverage", "passed": True, "failures": []},
        "coverage_summary": {
            "hard_target": {
                "families": 1,
                "package_aliases": 1,
                "covered_package_aliases": 1,
                "missing_package_aliases": 0,
                "reviewed_excluded_package_aliases": 0,
            },
            "validation_only": {"families": 1, "activated_families": 0},
            "source_gap": {"families": 1, "missing_source_packages": 1},
        },
        "hard_target_families": {
            "demography": {
                "label": "demography",
                "package_aliases": ["people"],
                "covered_package_aliases": ["people"],
                "missing_package_aliases": [],
                "reviewed_exclusions": {},
            }
        },
        "validation_only_families": {
            "demography.held_out": {
                "label": "demography",
                "package_aliases": ["older_people"],
                "activated_as_hard_target": False,
            }
        },
        "source_gap_families": {
            "income_tax": {
                "label": "income_tax",
                "missing_source_packages": ["tax: waits"],
            }
        },
        "active_target_aliases": ["people"],
        "active_target_families": ["demography"],
        "missing_hard_targets": [],
        "reviewed_exclusions": {},
        "validation_only_activated": [],
    }


def _without_categories(resources: dict) -> dict[str, dict]:
    """BE's two reference documents with no category declared, as NZ's are."""
    return {
        name: {
            **document,
            "hierarchy": {**document["hierarchy"], "categories": {}},
            "target_references": [
                {key: value for key, value in row.items() if key != "category_id"}
                for row in document["target_references"]
            ],
        }
        for name, document in (
            ("target_references", resources["target_references"]),
            ("holdout_references", resources["holdout_references"]),
        )
    }


def test_source_coverage_groups_references_without_a_category_by_family(
    be_spec: dict,
) -> None:
    # NZ's references name a family and no category. Without a fallback the
    # check would compare nothing and pass whatever the build calibrated.
    uncategorised = _without_categories(be_spec["resources"])
    omitted = demography_references("be")[0]["name"]

    payload = source_coverage_payload(
        country="be",
        target_references=uncategorised["target_references"],
        holdout_references=uncategorised["holdout_references"],
        diagnostics=calibration_diagnostics("be", omit=[omitted]),
        source_contract={},
    )

    assert "demography" in payload["hard_target_families"]
    assert payload["gate"]["passed"] is False
    assert payload["missing_hard_targets"] == [omitted]


def test_a_held_out_family_sharing_a_target_familys_name_is_its_own(
    be_spec: dict,
) -> None:
    # A held-out reference in a family a calibrated target also names is not
    # calibrated: the check must not count the target's family as the
    # held-out one's.
    uncategorised = _without_categories(be_spec["resources"])
    holdouts = uncategorised["holdout_references"]
    holdouts["target_references"][0] = {
        **holdouts["target_references"][0],
        "family": "demography",
    }

    payload = source_coverage_payload(
        country="be",
        target_references=uncategorised["target_references"],
        holdout_references=holdouts,
        diagnostics=calibration_diagnostics("be"),
        source_contract={},
    )

    assert payload["validation_only_activated"] == []
    assert payload["gate"]["passed"] is True
    assert "demography" in payload["hard_target_families"]


def test_the_added_files_are_the_ones_the_be_contract_declares() -> None:
    # The data shard names BE's added files by artifact key; the build
    # shard's writers must write the same files under the same keys.
    assert dict(SPEC_RELEASE_FILES) == contract_module._BE_ADDED_RELEASE_ARTIFACTS


def test_reform_validation_carries_no_reforms_yet() -> None:
    # No scored BE reform exists until microcosm#264. As the US writer
    # records when there is no out-of-sample reform, none was left
    # unsimulated, so the flag is true; publication refuses a false one.
    assert reform_validation_payload(country="be", period=2026) == {
        "schema_version": 1,
        "country": "be",
        "baseline_period": 2026,
        "scoring_window": None,
        "out_of_sample_simulated": True,
        "reforms": [],
    }
