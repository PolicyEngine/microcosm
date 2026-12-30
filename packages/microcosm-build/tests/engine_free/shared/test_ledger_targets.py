import json
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from microcosm.build.gates import (
    TargetCoverageRequirement,
    target_profile_coverage_gate,
)
from microcosm.build.ledger_artifact import (
    LexicalFloat,
    load_ledger_consumer_artifact,
)
from microcosm.build.ledger_targets import (
    LedgerHierarchyMetadataError,
    LedgerTargetMapping,
    LedgerTargetReference,
    _shift_period_years,
    _strict_scalar_equal,
    apply_ledger_target_profile,
    compile_ledger_target_references,
    constraint_bound_shadowing_dimensions,
    fact_matches_selector,
    hierarchy_seed_from_catalog,
    ledger_target_registry_parity_report,
    period_values_semantically_equal,
    reference_fact_selectors,
    restamp_reference_period,
    select_ledger_targets,
    select_ledger_targets_from_jsonl,
    selector_field_is_supported,
    target_spec_from_ledger_reference,
)
from microcosm.calibrate import (
    CalibrationHierarchySeed,
    HierarchyCategory,
    HierarchyDimension,
    HierarchyNode,
    TargetRegistry,
    TargetSpec,
)
from test_support.microcosm_build.chronicle_feed import (
    MALFORMED_PACKAGE_DIMENSION_VALUE_LABELS,
    PACKAGE_DIMENSION_VALUE_LABELS,
    chronicle_v4_fact_rows,
    chronicle_v5_fact_rows,
)

_FISCAL_MONTHS = [f"2025-{month:02d}" for month in range(4, 13)] + [
    f"2026-{month:02d}" for month in range(1, 4)
]


def _window_fact_row(month, *, value):
    row = _monthly_consumer_fact_row(month, value=value)
    row["source"]["vintage"] = "release_2026_06"
    row["source"]["source_file"] = "published-monthly-series.csv"
    row["source_release_key"] = "ledger.source_release.v2:window-fixture"
    row["source"]["source_sha256"] = "a" * 64
    return row


def _window_reference(**overrides):
    fields = {
        "name": "explicit fiscal observation window",
        "ledger_selector": {
            "source_name": "cms_medicaid",
            "period_type": "month",
            "period_value": _FISCAL_MONTHS,
        },
        "value_operation": "monthly_window_average",
        "period_match_policy": "source_window",
        "entity": "person",
        "measure": "enrollment",
        "period": 2025,
    }
    fields.update(overrides)
    return LedgerTargetReference(**fields)


def test_explicit_monthly_window_averages_cross_year_without_restamping_model():
    rows = [
        _window_fact_row(month, value=index)
        for index, month in enumerate(_FISCAL_MONTHS)
    ]
    # These observations are deliberately outside the selected window.
    rows += [
        _window_fact_row("2025-03", value=1000),
        _window_fact_row("2026-04", value=1000),
    ]
    (target,) = compile_ledger_target_references(
        rows[::-1], [_window_reference()], country="us"
    ).specs
    assert target.period == 2025
    assert target.value == 5.5  # Mean of the twelve source cells, including zero.
    assert target.metadata["ledger_member_fact_count"] == "12"
    assert target.metadata["ledger_fact_period"] == "2026-03"
    assert target.metadata["ledger_period_match_policy"] == "source_window"
    assert json.loads(target.metadata["ledger_source_months"]) == _FISCAL_MONTHS
    assert target.metadata["ledger_source_month_count"] == "12"
    assert (
        target.metadata["ledger_source_release_key"]
        == "ledger.source_release.v2:window-fixture"
    )
    assert target.metadata["ledger_source_sha256"] == "a" * 64


@pytest.mark.parametrize("defect", ["missing", "duplicate", "other-series"])
def test_monthly_window_requires_complete_unique_single_series(defect):
    rows = [_window_fact_row(month, value=1) for month in _FISCAL_MONTHS]
    if defect == "missing":
        rows.pop(0)
    elif defect == "duplicate":
        rows.append(_window_fact_row(_FISCAL_MONTHS[0], value=2))
        rows[-1]["aggregate_fact_key"] += "-duplicate"
    else:
        rows[0]["layout"]["groupby_value_id"] = "other-enrollment"
    with pytest.raises(ValueError, match="monthly window"):
        compile_ledger_target_references(rows, [_window_reference()], country="us")


@pytest.mark.parametrize(
    "fields",
    [
        {"value_operation": "sum"},
        {"period_match_policy": "latest_not_after"},
        {"period_match_policy": "exact"},
        {"period": None},
        {"ledger_selector": {"period_type": "year", "period_value": _FISCAL_MONTHS}},
        {"ledger_selector": {"period_type": "month", "period_value": []}},
        {"ledger_selector": {"period_type": "month", "period_value": "2025-04"}},
        {"ledger_selector": {"period_type": "month", "period_value": ["2025-4"]}},
        {"ledger_selector": {"period_type": "month", "period_value": ["2025-13"]}},
        {
            "ledger_selector": {
                "period_type": "month",
                "period_value": _FISCAL_MONTHS[::-1],
            }
        },
        {
            "ledger_selector": {
                "period_type": "month",
                "period_value": ["2025-04", "2025-04"],
            }
        },
    ],
)
def test_monthly_window_requires_paired_policy_and_explicit_ordered_months(fields):
    with pytest.raises(ValueError):
        _window_reference(**fields)


def test_monthly_window_direct_fact_route_cannot_bypass_coverage_or_selector():
    reference = _window_reference()
    with pytest.raises(ValueError, match="monthly window"):
        target_spec_from_ledger_reference(
            _window_fact_row("2026-03", value=99), reference
        )
    rows = [_window_fact_row(month, value=1) for month in _FISCAL_MONTHS]
    rows[-1]["period"]["value"] = "2026-04"
    with pytest.raises(ValueError, match="monthly window"):
        target_spec_from_ledger_reference(tuple(rows), reference)


def test_calendar_average_keeps_same_year_selection_and_future_fact_refusal():
    reference = _window_reference(
        value_operation="calendar_year_average", period_match_policy="latest_not_after"
    )
    rows = [
        _window_fact_row(month, value=index)
        for index, month in enumerate(_FISCAL_MONTHS)
    ]
    (target,) = compile_ledger_target_references(rows, [reference], country="us").specs
    assert target.value == 4  # Existing calendar semantics consume April–December.
    assert target.metadata["ledger_member_fact_count"] == "9"
    with pytest.raises(ValueError, match="at or before"):
        target_spec_from_ledger_reference(rows[-1], reference)


def _window_cell_rows():
    rows = []
    for index, month in enumerate(_FISCAL_MONTHS):
        for category, value in (("No", index), ("Yes", index + 20)):
            row = _window_fact_row(month, value=value)
            row["aggregate_fact_key"] += category
            row["legacy_fact_key"] += category
            row["semantic_fact_key"] += category
            row["dimensions"] = {"family": "unknown", "entitlement": category}
            row["source"]["vintage"] = "release_2026_06"
            row["source"]["source_file"] = "published-joint.csv"
            rows.append(row)
    return rows


def _sum_window_reference(**overrides):
    fields = {
        "value_operation": "monthly_window_sum_average",
        "value_operands": tuple(
            {"dimension_values": {"family": "unknown", "entitlement": category}}
            for category in ("No", "Yes")
        ),
    }
    fields.update(overrides)
    return _window_reference(**fields)


def test_monthly_window_sums_declared_cells_before_averaging_months():
    (target,) = compile_ledger_target_references(
        _window_cell_rows()[::-1], [_sum_window_reference()], country="us"
    ).specs
    assert target.value == 31  # Mean(index + index + 20), not mean of 24 cells.
    assert target.metadata["ledger_member_fact_count"] == "24"
    assert target.metadata["ledger_source_month_count"] == "12"
    assert target.metadata["ledger_source_cell_count_per_month"] == "2"
    assert len(json.loads(target.metadata["ledger_member_fact_keys"])) == 24


@pytest.mark.parametrize(
    "defect",
    [
        "missing-cell",
        "duplicate-cell",
        "extra-cell",
        "source-release",
        "measure",
        "geography",
        "entity",
        "source-package",
        "release-key",
        "raw-hash",
        "hidden-universe",
    ],
)
def test_monthly_window_cell_grid_refuses_incomplete_or_incompatible_members(defect):
    rows = _window_cell_rows()
    if defect == "missing-cell":
        rows.pop()
    elif defect in {"duplicate-cell", "extra-cell"}:
        row = _window_cell_rows()[0]
        row["aggregate_fact_key"] += "extra"
        row["legacy_fact_key"] += "extra"
        row["semantic_fact_key"] += "extra"
        if defect == "extra-cell":
            row["dimensions"]["entitlement"] = "all"
        rows.append(row)
    elif defect == "source-release":
        rows[0]["source"]["vintage"] = "different_release"
    elif defect == "source-package":
        rows[0]["layout"]["record_set_id"] = "different_package.2025-04"
    elif defect == "release-key":
        rows[0]["source_release_key"] = "other-release"
    elif defect == "raw-hash":
        rows[0]["source"]["source_sha256"] = "other-raw-source"
    elif defect == "hidden-universe":
        rows[0]["universe_constraints"]["constraints"] = [
            {"variable": "hidden_subset", "operator": "==", "value": "other"}
        ]
    elif defect == "measure":
        rows[0]["observed_measure"]["source_measure_id"] = "different_measure"
    elif defect == "geography":
        rows[0]["geography"]["id"] = "different_geography"
    else:
        rows[0]["entity"]["name"] = "different_entity"
    with pytest.raises(ValueError, match="monthly window"):
        compile_ledger_target_references(rows, [_sum_window_reference()], country="us")


@pytest.mark.parametrize(
    "operands",
    [
        (),
        ({"dimension_values": {"family": ["single", "couple"]}},),
        ({"dimension_values": {"family": "single"}},) * 2,
        (
            {"dimension_values": {"family": "single"}},
            {"dimension_values": {"entitlement": "Yes"}},
        ),
    ],
)
def test_monthly_window_sum_requires_disjoint_complete_scalar_operands(operands):
    with pytest.raises(ValueError, match="monthly window"):
        _sum_window_reference(value_operands=operands)


def test_monthly_window_does_not_override_projection_policy_or_declared_grid_size():
    rows = _window_cell_rows()
    rows[-1]["assertion"] = "source_projection"
    with pytest.raises(ValueError, match="monthly window"):
        compile_ledger_target_references(rows, [_sum_window_reference()], country="us")
    with pytest.raises(ValueError, match="assertion_policy"):
        target_spec_from_ledger_reference(tuple(rows), _sum_window_reference())
    (target,) = compile_ledger_target_references(
        rows,
        [_sum_window_reference(assertion_policy="allow_source_projection")],
        country="us",
    ).specs
    assert target.value == 31
    with pytest.raises(ValueError, match="expected_member_count"):
        compile_ledger_target_references(
            rows,
            [
                _sum_window_reference(
                    assertion_policy="allow_source_projection", expected_member_count=12
                )
            ],
            country="us",
        )


def test_monthly_window_preserves_distinct_fact_identity_for_each_member():
    rows = _window_cell_rows()
    rows[-1]["aggregate_fact_key"] = rows[0]["aggregate_fact_key"]
    with pytest.raises(ValueError, match="member fact identities"):
        target_spec_from_ledger_reference(tuple(rows), _sum_window_reference())


@pytest.mark.parametrize("field", ["source_release_key", "source_sha256"])
def test_single_series_monthly_window_refuses_mixed_publications(field):
    rows = [_window_fact_row(month, value=1) for month in _FISCAL_MONTHS]
    if field == "source_release_key":
        rows[0][field] = "other-release"
    else:
        rows[0]["source"][field] = "other-raw-hash"
    with pytest.raises(ValueError, match="source publication"):
        compile_ledger_target_references(rows, [_window_reference()], country="us")


def _ledger_fact(**overrides):
    fact = {
        "fact_key": "ledger.fact.v1:abc123",
        "source_record_id": "irs_soi.ty2023.table_1_1.all.adjusted_gross_income",
        "value": 15_286_017_359_000,
        "period": {"type": "tax_year", "value": 2023},
        "geography": {
            "level": "country",
            "id": "0100000US",
            "name": "United States",
            "vintage": "2020_census",
        },
        "entity": {"name": "tax_unit", "role": "filing_unit"},
        "measure": {
            "concept": "us:statutes/26/62#adjusted_gross_income",
            "unit": "usd",
            "source_concept": "irs_soi.adjusted_gross_income",
            "concept_relation": "exact",
            "concept_authority": "ledger-us",
            "legal_vintage": "tax_year_2023",
        },
        "aggregation": {"method": "sum"},
        "source": {
            "source_name": "irs_soi",
            "source_table": "Publication 1304 Table 1.1",
            "source_file": "23in11si.xls",
            "url": "https://www.irs.gov/pub/irs-soi/23in11si.xls",
            "vintage": "tax_year_2023",
        },
        "filters": {"income_range": "all", "filing_status": "all"},
        "domain": "all_individual_income_tax_returns",
        "layout": {
            "record_set_id": "irs_soi.ty2023.table_1_1",
            "groupby_dimension": "us:statutes/26/62#adjusted_gross_income",
            "groupby_value_id": "all",
            "measure_id": "adjusted_gross_income",
        },
    }
    fact.update(overrides)
    return fact


def _consumer_fact_row(**overrides):
    row = {
        "aggregate_fact_key": "ledger.aggregate_fact.v2:abc123",
        "legacy_fact_key": "ledger.fact.v1:abc123",
        "label": "United States adjusted gross income",
        "lineage": {
            "source_record_id": "irs_soi.ty2023.table_1_1.all.adjusted_gross_income",
            "source_cell_keys": ["ledger.source_cell.v1:cell"],
            "source_row_keys": [],
        },
        "value": 15_286_017_359_000,
        "period": {"type": "tax_year", "value": 2023},
        "geography": {
            "level": "country",
            "id": "0100000US",
            "name": "United States",
            "vintage": "2020_census",
        },
        "entity": {"name": "tax_unit", "role": "filing_unit"},
        "observed_measure": {
            "source_name": "irs_soi",
            "source_table": "Publication 1304 Table 1.1",
            "source_measure_id": "adjusted_gross_income",
            "source_concept": "irs_soi.adjusted_gross_income",
            "unit": "usd",
        },
        "concept_alignment": {
            "source_concept": "irs_soi.adjusted_gross_income",
            "canonical_concept": "us:statutes/26/62#adjusted_gross_income",
            "relation": "exact",
            "authority": "ledger-us",
            "legal_vintage": "tax_year_2023",
        },
        "aggregation": {"method": "sum"},
        "source": {
            "source_name": "irs_soi",
            "source_table": "Publication 1304 Table 1.1",
            "source_file": "23in11si.xls",
            "url": "https://www.irs.gov/pub/irs-soi/23in11si.xls",
            "vintage": "tax_year_2023",
        },
        "dimensions": {"income_range": "all", "filing_status": "all"},
        "dimension_labels": {
            "us:statutes/26/62#adjusted_gross_income": ("Adjusted gross income band"),
            "income_range": "Income range",
            "filing_status": "Filing status",
        },
        "dimension_value_labels": {
            "us:statutes/26/62#adjusted_gross_income": {
                "all": "All adjusted gross income returns"
            },
            "income_range": {"all": "All income ranges"},
            "filing_status": {"all": "All filing statuses"},
        },
        "universe_constraints": {"domain": "all_individual_income_tax_returns"},
        "layout": {
            "record_set_id": "irs_soi.ty2023.table_1_1",
            "groupby_dimension": "us:statutes/26/62#adjusted_gross_income",
            "groupby_value_id": "all",
            "groupby_value_label": "All adjusted gross income returns",
            "measure_id": "adjusted_gross_income",
        },
    }
    row.update(overrides)
    return row


def _consumer_fact_row_for_period(source_period: int, *, value: float):
    return _consumer_fact_row(
        aggregate_fact_key=f"ledger.aggregate_fact.v2:agi-{source_period}",
        legacy_fact_key=f"ledger.fact.v1:agi-{source_period}",
        semantic_fact_key=f"ledger.semantic_fact.v2:agi-{source_period}",
        lineage={
            "source_record_id": (
                f"irs_soi.ty{source_period}.table_1_1.all.adjusted_gross_income"
            ),
            "source_cell_keys": ["ledger.source_cell.v1:cell"],
            "source_row_keys": [],
        },
        value=value,
        period={"type": "tax_year", "value": source_period},
        source={
            "source_name": "irs_soi",
            "source_table": "Publication 1304 Table 1.1",
            "source_file": f"{str(source_period)[-2:]}in11si.xls",
            "url": f"https://www.irs.gov/pub/irs-soi/{str(source_period)[-2:]}in11si.xls",
            "vintage": f"tax_year_{source_period}",
        },
        layout={
            "record_set_id": f"irs_soi.ty{source_period}.table_1_1",
            "groupby_dimension": "us:statutes/26/62#adjusted_gross_income",
            "groupby_value_id": "all",
            "measure_id": "adjusted_gross_income",
        },
    )


def _exact_agi_reference(**overrides) -> LedgerTargetReference:
    values = {
        "name": "exact SOI AGI total",
        "ledger_selector": {
            "source_name": "irs_soi",
            "source_measure_id": "adjusted_gross_income",
            "period_type": "tax_year",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "tax_unit",
            "layout_groupby_value_id": "all",
        },
        "entity": "tax_unit",
        "measure": "adjusted_gross_income",
        "period": 2023,
        "family": "irs_soi",
        "period_match_policy": "exact",
        "hierarchy": CalibrationHierarchySeed(
            provider=HierarchyNode("irs_soi", "IRS Statistics of Income"),
            category=HierarchyCategory(
                "irs_soi.adjusted_gross_income",
                "Adjusted gross income",
                "irs_soi",
            ),
            target_label="Adjusted gross income",
        ),
    }
    values.update(overrides)
    return LedgerTargetReference(**values)


def _monthly_consumer_fact_row(source_period: str, *, value: float):
    normalized_period = source_period.replace("-", "_")
    return _consumer_fact_row(
        aggregate_fact_key=f"ledger.aggregate_fact.v2:medicaid-{normalized_period}",
        legacy_fact_key=f"ledger.fact.v1:medicaid-{normalized_period}",
        semantic_fact_key=f"ledger.semantic_fact.v2:medicaid-{normalized_period}",
        lineage={
            "source_record_id": (
                f"cms_medicaid.month{normalized_period}."
                "us.total_medicaid_chip_enrollment"
            ),
            "source_cell_keys": ["ledger.source_cell.v1:cell"],
            "source_row_keys": [],
        },
        value=value,
        period={"type": "month", "value": source_period},
        source={
            "source_name": "cms_medicaid",
            "source_table": "Medicaid and CHIP enrollment",
            "source_file": f"enrollment_{normalized_period}.csv",
            "url": "https://data.medicaid.gov/",
            "vintage": f"month_{normalized_period}",
        },
        entity={"name": "person"},
        layout={
            "record_set_id": f"cms_medicaid.month{normalized_period}",
            "groupby_dimension": "program",
            "groupby_value_id": "total_medicaid_chip_enrollment",
            "measure_id": "total_medicaid_chip_enrollment",
        },
        observed_measure={
            "source_name": "cms_medicaid",
            "source_measure_id": "total_medicaid_chip_enrollment",
            "source_concept": "cms.total_medicaid_chip_enrollment",
            "unit": "people",
        },
    )


def _spi_area_fact(
    measure_id: str,
    *,
    value: float,
    aggregation: str,
    fact_key: str,
) -> dict[str, object]:
    return _consumer_fact_row(
        aggregate_fact_key=fact_key,
        legacy_fact_key=fact_key.replace("aggregate_fact.v2", "fact.v1"),
        semantic_fact_key=fact_key.replace("aggregate_fact.v2", "semantic_fact.v2"),
        lineage={
            "source_record_id": f"hmrc.spi.local.{measure_id}",
            "source_cell_keys": ["ledger.source_cell.v1:spi"],
            "source_row_keys": [],
        },
        value=value,
        period={"type": "tax_year", "value": 2025},
        geography={
            "level": "constituency",
            "id": "E14000001",
            "name": "Example constituency",
            "vintage": "pcon_2024",
        },
        entity={"name": "person", "role": "taxpayer"},
        observed_measure={
            "source_name": "hmrc",
            "source_measure_id": measure_id,
            "source_concept": f"hmrc.{measure_id}",
            "unit": "count" if measure_id.endswith("_count") else "gbp",
        },
        concept_alignment={
            "source_concept": f"hmrc.{measure_id}",
            "canonical_concept": f"hmrc.{measure_id}",
            "relation": "exact",
            "authority": "hmrc",
            "legal_vintage": "tax_year_2025",
        },
        aggregation={"method": aggregation},
        source={
            "source_name": "hmrc",
            "source_table": "Synthetic SPI local income by area",
            "source_file": "synthetic.ods",
            "url": "https://example.invalid/synthetic-spi",
            "vintage": "tax_year_2025",
        },
        dimensions={},
        layout={
            "record_set_id": "hmrc.spi.local.by_area",
            "record_set_spec_id": "uk.local_geography.spi_income.by_constituency.v1",
            "groupby_dimension": "",
            "groupby_value_id": "",
            "measure_id": measure_id,
        },
    )


def _hierarchy_target(
    name: str,
    *,
    value: float,
    geography_level: str,
    geography_id: str,
    state_fips: str | None = None,
) -> TargetSpec:
    metadata = {
        "ledger_geography_level": geography_level,
        "ledger_geography_id": geography_id,
        "target_role": "population_age",
        "source_measure_id": "population",
        "target_period": "2024",
        "materializer": "population_age",
        "measure_mode": "indicator_sum",
        "age_lower_bound": "0",
        "age_upper_bound": "5",
        "age_group": "age_0_to_4",
    }
    if state_fips is not None:
        metadata["state_fips"] = state_fips
    return TargetSpec(
        name=name,
        entity="household",
        measure=name,
        value=value,
        period=2024,
        source="source",
        family="census_population",
        metadata=metadata,
    )


def _hierarchy_profile() -> dict[str, object]:
    return {
        "schema_version": 1,
        "hierarchy_reconciliations": [
            {
                "id": "test_cd_to_state",
                "method": "scale_children_to_parent",
                "enabled_when": {"apply_hierarchy": True},
                "child_geography_level": "congressional_district",
                "parent_geography_level": "state",
                "parent_geography_id": {"template": "0400000US{state_fips}"},
                "child_completeness": {
                    "child_id_metadata_key": "ledger_geography_id",
                    "parent_key_metadata_key": "state_fips",
                    "on_incomplete": "fail",
                    "expected_child_count_by_parent_key": {"01": 2},
                },
                "match": {
                    "spec_fields": ["entity", "period", "family", "filter"],
                    "metadata_keys": [
                        "target_period",
                        "target_role",
                        "source_measure_id",
                        "materializer",
                        "measure_mode",
                        "age_lower_bound",
                        "age_upper_bound",
                        "age_group",
                    ],
                },
            }
        ],
    }


def test__given_supported_ledger_fact__then_microcosm_target_preserves_lineage() -> (
    None
):
    # Given
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        },
        entity_by_ledger_entity={"tax_unit": "tax_unit"},
        family_by_source_name={"irs_soi": "irs_soi"},
        filter_by_domain={"all_individual_income_tax_returns": "is_tax_return"},
    )

    # When
    selection = select_ledger_targets([_ledger_fact()], mapping)
    registry = selection.to_registry(country="us")

    # Then
    assert not selection.unsupported
    assert len(registry) == 1
    spec = registry.specs[0]
    assert spec.name == "ledger.fact.v1:abc123"
    assert spec.measure == "adjusted_gross_income"
    assert spec.filter == "is_tax_return"
    assert spec.family == "irs_soi"
    assert spec.metadata["ledger_source"] == "policyengine-ledger-data"
    assert (
        spec.metadata["ledger_source_record_id"]
        == "irs_soi.ty2023.table_1_1.all.adjusted_gross_income"
    )
    assert spec.metadata["ledger_filter_income_range"] == "all"
    assert spec.metadata["ledger_layout_record_set_id"] == "irs_soi.ty2023.table_1_1"


def test__given_consumer_contract_row__then_microcosm_target_preserves_lineage() -> (
    None
):
    # Given
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        },
        entity_by_ledger_entity={"tax_unit": "tax_unit"},
        filter_by_domain={"all_individual_income_tax_returns": "is_tax_return"},
    )

    # When
    selection = select_ledger_targets([_consumer_fact_row()], mapping)

    # Then
    assert not selection.unsupported
    spec = selection.specs[0]
    assert spec.name == "ledger.aggregate_fact.v2:abc123"
    assert spec.measure == "adjusted_gross_income"
    assert (
        spec.metadata["ledger_source_record_id"]
        == "irs_soi.ty2023.table_1_1.all.adjusted_gross_income"
    )
    assert spec.metadata["ledger_fact_key"] == "ledger.aggregate_fact.v2:abc123"
    assert spec.metadata["ledger_fact_label"] == ("United States adjusted gross income")
    assert spec.metadata["diagnostic_target_label"] == (
        "United States adjusted gross income"
    )
    assert spec.metadata["ledger_source_concept"] == "irs_soi.adjusted_gross_income"
    assert (
        spec.metadata["ledger_layout_groupby_value_label"]
        == "All adjusted gross income returns"
    )


def test__given_consumer_contract_jsonl__then_microcosm_selects_targets(
    tmp_path,
) -> None:
    # Given
    path = tmp_path / "consumer_facts.jsonl"
    path.write_text(json.dumps(_consumer_fact_row()) + "\n")
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        },
        entity_by_ledger_entity={"tax_unit": "tax_unit"},
        filter_by_domain={"all_individual_income_tax_returns": "is_tax_return"},
    )

    # When
    selection = select_ledger_targets_from_jsonl(path, mapping)

    # Then
    assert not selection.unsupported
    assert selection.specs[0].name == "ledger.aggregate_fact.v2:abc123"


def test__given_ledger_target_reference__then_it_compiles_model_mapping() -> None:
    # Given
    reference = LedgerTargetReference(
        name="nation/irs/adjusted gross income/total",
        ledger_fact_key="ledger.aggregate_fact.v2:abc123",
        entity="tax_unit",
        measure="adjusted_gross_income",
        filter="is_tax_return",
        period=2024,
        source="IRS SOI Table 1.1",
        family="irs_soi",
        metadata={"target_role": "soi_fiscal_distribution"},
        uprating_index="cpi_u",
        uprating_from_period=2023,
        uprating_to_period=2024,
    )

    # When
    registry = compile_ledger_target_references(
        [_consumer_fact_row()],
        [reference],
        country="us",
    )

    # Then
    spec = registry.specs[0]
    assert spec.name == "nation/irs/adjusted gross income/total"
    assert spec.entity == "tax_unit"
    assert spec.measure == "adjusted_gross_income"
    assert spec.filter == "is_tax_return"
    assert spec.period == 2024
    assert spec.source.startswith("irs_soi | Publication 1304 Table 1.1")
    assert spec.metadata["target_role"] == "soi_fiscal_distribution"
    assert spec.metadata["uprating_index"] == "cpi_u"
    assert spec.metadata["uprating_from_period"] == "2023"
    assert spec.metadata["uprating_to_period"] == "2024"


def test__given_mean_fact_without_time_mean_contract__then_compilation_fails() -> None:
    # Given a mean-aggregated fact whose Microcosm mapping does NOT declare the
    # fact_aggregation=time_mean contract
    reference = LedgerTargetReference(
        name="usda_snap.fy2024.national_average_monthly_persons.national_total",
        ledger_fact_key="ledger.aggregate_fact.v2:abc123",
        entity="household",
        measure="snap_person_indicator",
        period=2024,
        source="USDA FNS",
        family="usda_snap",
    )

    # When / Then
    with pytest.raises(ValueError, match="unsupported aggregation 'mean'"):
        compile_ledger_target_references(
            [
                _consumer_fact_row(
                    value=41_700_000,
                    aggregation={"method": "mean"},
                    observed_measure={
                        "source_name": "usda_snap",
                        "source_table": "SNAP participation summary",
                        "source_measure_id": "average_monthly_persons",
                        "source_concept": "usda_snap.average_monthly_persons",
                        "unit": "count",
                    },
                )
            ],
            [reference],
            country="us",
        )


def test__given_count_ledger_target_reference__then_compilation_fails() -> None:
    # Given
    reference = LedgerTargetReference(
        name="census_pep.cy2024.national_resident_population_age.0_to_4.population",
        ledger_fact_key="ledger.aggregate_fact.v2:abc123",
        entity="person",
        measure="person_count",
        filter="age_0_to_4",
        period=2024,
        source="Census PEP",
        family="census_population",
    )

    # When / Then
    with pytest.raises(ValueError, match="unsupported aggregation 'count'"):
        compile_ledger_target_references(
            [
                _consumer_fact_row(
                    value=18_000_000,
                    aggregation={"method": "count"},
                    observed_measure={
                        "source_name": "census_pep",
                        "source_table": ("Annual Estimates of the Resident Population"),
                        "source_measure_id": "population",
                        "source_concept": "census_pep.resident_population",
                        "unit": "count",
                    },
                )
            ],
            [reference],
            country="us",
        )


def test__given_duplicate_semantic_facts__then_aggregate_reference_still_compiles() -> (
    None
):
    # Given
    first = _consumer_fact_row(semantic_fact_key="ledger.semantic_fact.v2:shared")
    second = _consumer_fact_row(
        aggregate_fact_key="ledger.aggregate_fact.v2:def456",
        legacy_fact_key="ledger.fact.v1:def456",
        semantic_fact_key="ledger.semantic_fact.v2:shared",
        lineage={
            "source_record_id": "irs_soi.ty2023.table_1_1.all.total_tax",
            "source_cell_keys": ["ledger.source_cell.v1:cell2"],
            "source_row_keys": [],
        },
        value=2_000_000_000_000,
        observed_measure={
            "source_name": "irs_soi",
            "source_table": "Publication 1304 Table 1.1",
            "source_measure_id": "total_tax",
            "source_concept": "irs_soi.total_income_tax",
            "unit": "usd",
        },
        concept_alignment={
            "source_concept": "irs_soi.total_income_tax",
            "canonical_concept": "us:statutes/26/1#income_tax",
            "relation": "exact",
            "authority": "ledger-us",
            "legal_vintage": "tax_year_2023",
        },
        layout={
            "record_set_id": "irs_soi.ty2023.table_1_1",
            "groupby_dimension": "us:statutes/26/62#adjusted_gross_income",
            "groupby_value_id": "all",
            "measure_id": "total_tax",
        },
    )
    reference = LedgerTargetReference(
        name="nation/irs/total tax/total",
        ledger_fact_key="ledger.aggregate_fact.v2:def456",
        entity="tax_unit",
        measure="income_tax",
        period=2024,
        family="irs_soi",
    )

    # When
    registry = compile_ledger_target_references(
        [first, second],
        [reference],
        country="us",
    )

    # Then
    assert registry.specs[0].value == 2_000_000_000_000
    assert (
        registry.specs[0].metadata["ledger_source_record_id"]
        == "irs_soi.ty2023.table_1_1.all.total_tax"
    )


def test__given_ambiguous_ledger_reference_identifier__then_compilation_fails() -> None:
    # Given
    first = _consumer_fact_row(semantic_fact_key="ledger.semantic_fact.v2:shared")
    second = _consumer_fact_row(
        aggregate_fact_key="ledger.aggregate_fact.v2:def456",
        legacy_fact_key="ledger.fact.v1:def456",
        semantic_fact_key="ledger.semantic_fact.v2:shared",
        lineage={
            "source_record_id": "irs_soi.ty2023.table_1_1.all.total_tax",
            "source_cell_keys": ["ledger.source_cell.v1:cell2"],
            "source_row_keys": [],
        },
    )
    reference = LedgerTargetReference(
        name="ambiguous semantic reference",
        ledger_fact_key="ledger.semantic_fact.v2:shared",
        entity="tax_unit",
        measure="adjusted_gross_income",
    )

    # When / Then
    with pytest.raises(ValueError, match="matched multiple Ledger facts"):
        compile_ledger_target_references(
            [first, second],
            [reference],
            country="us",
        )


def test__given_missing_ledger_reference_fact__then_compilation_fails() -> None:
    # Given
    reference = LedgerTargetReference(
        name="missing fact target",
        ledger_fact_key="ledger.aggregate_fact.v2:missing",
        entity="tax_unit",
        measure="adjusted_gross_income",
    )

    # When / Then
    with pytest.raises(ValueError, match="did not match a Ledger fact identifier"):
        compile_ledger_target_references(
            [_consumer_fact_row()], [reference], country="us"
        )


def test__given_selector_matches_multiple_years__then_latest_source_period_is_used() -> (
    None
):
    # Given
    reference = LedgerTargetReference(
        name="latest SOI AGI total",
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "adjusted_gross_income",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "tax_unit",
            "layout_groupby_value_id": "all",
        },
        entity="tax_unit",
        measure="adjusted_gross_income",
        period=2024,
        family="irs_soi",
    )

    # When
    registry = compile_ledger_target_references(
        [
            _consumer_fact_row_for_period(2022, value=14_000_000_000_000),
            _consumer_fact_row_for_period(2023, value=15_000_000_000_000),
        ],
        [reference],
        country="us",
    )

    # Then
    spec = registry.specs[0]
    assert spec.value == 15_000_000_000_000
    assert (
        spec.metadata["ledger_source_record_id"]
        == "irs_soi.ty2023.table_1_1.all.adjusted_gross_income"
    )


def _fiscal_year_row(label: int, *, value: float, coverage: bool):
    row = _consumer_fact_row_for_period(label, value=value)
    row["period"] = {"type": "fiscal_year", "value": label}
    if coverage:
        # DfT labels the reporting year by its March end year: label 2025
        # covers April 2024 to March 2025.
        row["period_coverage"] = {
            "basis": "fiscal",
            "start_date": f"{label - 1}-04-01",
            "end_date": f"{label}-03-31",
            "notes": "DfT labels the reporting year by its March end year.",
        }
    return row


def test__given_fiscal_year_facts_with_coverage__then_the_start_year_is_compared() -> (
    None
):
    # Given: a closing-year publisher (label 2026 covers FY2025-26) and the
    # 2025 calibration period.
    reference = LedgerTargetReference(
        name="latest SOI AGI total",
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "adjusted_gross_income",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "tax_unit",
            "layout_groupby_value_id": "all",
        },
        entity="tax_unit",
        measure="adjusted_gross_income",
        period=2025,
        family="irs_soi",
    )

    # When
    registry = compile_ledger_target_references(
        [
            _fiscal_year_row(2025, value=1.0, coverage=True),
            _fiscal_year_row(2026, value=2.0, coverage=True),
            _fiscal_year_row(2027, value=3.0, coverage=True),
        ],
        [reference],
        country="us",
    )

    # Then: the label-2026 fact is FY2025-26, the latest not after 2025.
    spec = registry.specs[0]
    assert spec.value == 2.0
    assert spec.metadata["ledger_fact_period"] == "2025"
    assert spec.metadata["ledger_fact_period_label"] == "2026"


def test__given_fiscal_year_facts_without_coverage__then_the_label_is_compared() -> (
    None
):
    reference = LedgerTargetReference(
        name="latest SOI AGI total",
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "adjusted_gross_income",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "tax_unit",
            "layout_groupby_value_id": "all",
        },
        entity="tax_unit",
        measure="adjusted_gross_income",
        period=2025,
        family="irs_soi",
    )

    registry = compile_ledger_target_references(
        [
            _fiscal_year_row(2025, value=1.0, coverage=False),
            _fiscal_year_row(2026, value=2.0, coverage=False),
        ],
        [reference],
        country="us",
    )

    spec = registry.specs[0]
    assert spec.value == 1.0
    assert spec.metadata["ledger_fact_period"] == "2025"
    assert "ledger_fact_period_label" not in spec.metadata


def _agi_reference(**overrides) -> LedgerTargetReference:
    return LedgerTargetReference(
        **{
            "name": "SOI AGI total",
            "ledger_selector": {
                "source_name": "irs_soi",
                "source_measure_id": "adjusted_gross_income",
                "geography_level": "country",
                "geography_id": "0100000US",
                "entity_name": "tax_unit",
                "layout_groupby_value_id": "all",
            },
            "entity": "tax_unit",
            "measure": "adjusted_gross_income",
            "period": 2023,
            "family": "irs_soi",
            **overrides,
        }
    )


def test__given_an_observation_period__then_facts_are_selected_there() -> None:
    """A declared observation period moves fact selection, not the target.

    DfE's January census for model year Y is January Y + 1 (microcosm#1095
    D5): the reference keeps its target period and selects its fact at the
    period the measure observes, which may follow the target period.
    """

    rows = [
        _consumer_fact_row_for_period(2022, value=14_000_000_000_000),
        _consumer_fact_row_for_period(2023, value=15_000_000_000_000),
        _consumer_fact_row_for_period(2024, value=16_000_000_000_000),
        _consumer_fact_row_for_period(2025, value=17_000_000_000_000),
    ]
    (plain,) = compile_ledger_target_references(
        rows, [_agi_reference()], country="us"
    ).specs
    assert plain.value == 15_000_000_000_000
    assert "ledger_observation_period" not in plain.metadata

    (observed,) = compile_ledger_target_references(
        rows, [_agi_reference(observation_period=2024)], country="us"
    ).specs
    assert observed.value == 16_000_000_000_000
    assert observed.period == 2023
    assert observed.metadata["ledger_observation_period"] == "2024"

    (exact,) = compile_ledger_target_references(
        rows,
        [_agi_reference(observation_period=2024, period_match_policy="exact")],
        country="us",
    ).specs
    assert exact.value == 16_000_000_000_000


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"observation_period": "not a period"}, "not a parseable period"),
        (
            {"observation_period": 2024, "value_operation": "calendar_year_window"},
            "composes periods of its own",
        ),
    ],
)
def test__given_an_observation_period_the_reference_cannot_honour__then_it_is_refused(
    overrides, message
) -> None:
    with pytest.raises(ValueError, match=message):
        _agi_reference(**overrides)


def test__given_exact_period_policy__then_only_the_target_period_is_used() -> None:
    registry = compile_ledger_target_references(
        [
            _consumer_fact_row_for_period(2022, value=14_000_000_000_000),
            _consumer_fact_row_for_period(2023, value=15_000_000_000_000),
        ],
        [_exact_agi_reference()],
        country="us",
    )

    (spec,) = registry.specs
    assert spec.value == 15_000_000_000_000
    assert spec.period == 2023
    assert spec.metadata["ledger_period_match_policy"] == "exact"


@pytest.mark.parametrize(
    ("reference_period", "fact_period"),
    [
        (2023, "tax_year_2023"),
        ("tax_year_2023", 2023),
    ],
)
def test__given_equivalent_exact_period_labels__then_target_period_is_used(
    reference_period, fact_period
) -> None:
    fact = _consumer_fact_row_for_period(2023, value=15_000_000_000_000)
    fact["period"]["value"] = fact_period

    registry = compile_ledger_target_references(
        [fact],
        [_exact_agi_reference(period=reference_period)],
        country="us",
    )

    (spec,) = registry.specs
    assert spec.value == 15_000_000_000_000
    assert spec.period == reference_period


@pytest.mark.parametrize(
    ("reference_period", "fact_period"),
    [
        ("academic_year_2023_24", "ay2023_24"),
        ("ay_2023_24", "academic-year-2023-2024"),
        ("academic_year_1999_00", "ay1999_2000"),
    ],
)
def test__given_equivalent_academic_period_labels__then_exact_match_uses_shared_parser(
    reference_period, fact_period
) -> None:
    fact = _consumer_fact_row_for_period(2023, value=15_000_000_000_000)
    fact["period"] = {"type": "academic_year", "value": fact_period}
    reference = LedgerTargetReference(
        name="academic-year total",
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "adjusted_gross_income",
            "period_type": "academic_year",
            "geography_level": "country",
            "geography_id": "0100000US",
        },
        entity="tax_unit",
        measure="adjusted_gross_income",
        period=reference_period,
        family="irs_soi",
        period_match_policy="exact",
    )

    registry = compile_ledger_target_references([fact], [reference], country="us")

    (spec,) = registry.specs
    assert spec.period == reference_period


@pytest.mark.parametrize(
    ("reference_period", "fact_period"),
    [
        ("academic_year_2023_24", "ay2023_25"),
        ("academic_year_2023_24", "ay2023_04"),
        ("academic_year_2023_24", "ay2023"),
        ("academic_year_2023_25", "academic_year_2023_25"),
    ],
)
@pytest.mark.parametrize(
    "resolution_route", ["selector", "ledger_fact_key", "ledger_source_record_id"]
)
def test_exact_academic_periods_do_not_discard_the_range_end(
    reference_period, fact_period, resolution_route
) -> None:
    fact = _consumer_fact_row_for_period(2023, value=15_000_000_000_000)
    fact["period"] = {"type": "academic_year", "value": fact_period}
    identifiers = (
        {}
        if resolution_route == "selector"
        else {
            resolution_route: (
                fact["aggregate_fact_key"]
                if resolution_route == "ledger_fact_key"
                else fact["lineage"]["source_record_id"]
            )
        }
    )
    reference = LedgerTargetReference(
        name="academic-year total",
        **identifiers,
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "adjusted_gross_income",
            "period_type": "academic_year",
        },
        entity="tax_unit",
        measure="adjusted_gross_income",
        period=reference_period,
        period_match_policy="exact",
    )

    with pytest.raises(ValueError, match="exact (target )?period"):
        compile_ledger_target_references([fact], [reference], country="us")


@pytest.mark.parametrize(
    "value_operation",
    ["calendar_year_average", "latest_plateau"],
)
def test__given_exact_period_with_subperiod_operation__then_reference_is_refused(
    value_operation,
) -> None:
    with pytest.raises(
        ValueError,
        match="does not support value_operation",
    ):
        LedgerTargetReference(
            name="unsupported exact aggregate",
            ledger_selector={"source_name": "official_series"},
            value_operation=value_operation,
            entity="person",
            measure="people",
            period=2025,
            period_match_policy="exact",
        )


def test__given_equivalent_exact_period_label__then_period_type_still_matches() -> None:
    fact = _consumer_fact_row_for_period(2023, value=15_000_000_000_000)
    fact["period"] = {"type": "calendar_year", "value": "tax_year_2023"}

    with pytest.raises(ValueError, match="did not match a Ledger fact selector"):
        compile_ledger_target_references(
            [fact],
            [_exact_agi_reference(period=2023)],
            country="us",
        )


def test__given_exact_identifier__then_declared_period_type_still_matches() -> None:
    fact = _consumer_fact_row_for_period(2023, value=15_000_000_000_000)
    fact["period"]["type"] = "calendar_year"
    reference = _exact_agi_reference(
        ledger_fact_key=fact["aggregate_fact_key"],
        period="tax_year_2023",
    )

    with pytest.raises(ValueError, match="requires exact period"):
        compile_ledger_target_references([fact], [reference], country="us")


def test__given_exact_period_policy__then_stale_observation_is_refused() -> None:
    with pytest.raises(ValueError, match="exact target period 2023"):
        compile_ledger_target_references(
            [_consumer_fact_row_for_period(2022, value=14_000_000_000_000)],
            [_exact_agi_reference()],
            country="us",
        )


def test__given_exact_period_projection__then_explicit_projection_is_used() -> None:
    projection = _consumer_fact_row_for_period(2023, value=15_000_000_000_000)
    projection["assertion"] = "source_projection"
    registry = compile_ledger_target_references(
        [projection],
        [
            _exact_agi_reference(
                assertion_policy="allow_source_projection",
            )
        ],
        country="us",
    )

    (spec,) = registry.specs
    assert spec.value == 15_000_000_000_000
    assert spec.metadata["ledger_resolved_assertion"] == "source_projection"
    assert spec.metadata["ledger_assertion_policy"] == "allow_source_projection"
    assert spec.metadata["ledger_period_match_policy"] == "exact"


def test__given_geography_vintage_selector__then_only_that_vintage_matches() -> None:
    old_vintage = _consumer_fact_row(
        aggregate_fact_key="ledger.aggregate_fact.v2:old-vintage",
        legacy_fact_key="ledger.fact.v1:old-vintage",
        value=14_000_000_000_000,
        geography={
            "level": "country",
            "id": "0100000US",
            "name": "United States",
            "vintage": "2010_census",
        },
    )
    current_vintage = _consumer_fact_row(value=15_000_000_000_000)
    reference = _exact_agi_reference(
        ledger_selector={
            **dict(_exact_agi_reference().ledger_selector),
            "geography_vintage": "2020_census",
        }
    )

    registry = compile_ledger_target_references(
        [old_vintage, current_vintage],
        [reference],
        country="us",
    )

    (spec,) = registry.specs
    assert spec.value == 15_000_000_000_000
    assert spec.metadata["ledger_selector_geography_vintage"] == "2020_census"


def test__given_exact_period_policy_without_period__then_reference_is_refused() -> None:
    with pytest.raises(ValueError, match="requires an explicit target period"):
        _exact_agi_reference(period=None)


def test__given_period_bearing_groupby_value__then_latest_source_period_is_used() -> (
    None
):
    reference = LedgerTargetReference(
        name="latest CGT total",
        ledger_selector={
            "source_name": "hmrc",
            "source_measure_id": "total_gains",
            "source_concept": "hmrc.cgt_gains_total",
            "geography_level": "country",
            "geography_id": "K02000001",
        },
        entity="person",
        measure="capital_gains",
        period=2025,
        family="hmrc_cgt",
    )
    older = _consumer_fact_row(
        aggregate_fact_key="ledger.aggregate_fact.v2:cgt-2022",
        legacy_fact_key="ledger.fact.v1:cgt-2022",
        value=60_000_000_000,
        source={"source_name": "hmrc"},
        observed_measure={
            "source_name": "hmrc",
            "source_measure_id": "total_gains",
            "source_concept": "hmrc.cgt_gains_total",
            "unit": "gbp",
        },
        period={"type": "tax_year", "value": 2022},
        geography={"level": "country", "id": "K02000001"},
        entity={"name": "person"},
        dimensions={},
        layout={
            "record_set_id": "hmrc.cgt_statistics_2025.table1.ty2022",
            "groupby_dimension": "hmrc.cgt_table1_line",
            "groupby_value_id": "ty2022",
            "measure_id": "total_gains",
        },
    )
    newer = _consumer_fact_row(
        **{
            **older,
            "aggregate_fact_key": "ledger.aggregate_fact.v2:cgt-2023",
            "legacy_fact_key": "ledger.fact.v1:cgt-2023",
            "value": 65_900_000_000,
            "period": {"type": "tax_year", "value": 2023},
            "layout": {
                "record_set_id": "hmrc.cgt_statistics_2025.table1.ty2023",
                "groupby_dimension": "hmrc.cgt_table1_line",
                "groupby_value_id": "ty2023",
                "measure_id": "total_gains",
            },
        }
    )

    registry = compile_ledger_target_references(
        [older, newer], [reference], country="uk"
    )

    assert registry.specs[0].value == 65_900_000_000


@pytest.mark.parametrize(
    ("layout_field", "older_value", "newer_value"),
    [
        ("record_set_id", "irs_soi.ty2022.table_1_1", "irs_soi.ty2023.table_1_2"),
        ("record_set_id", "irs_soi.ty2022.1", "irs_soi.ty2023.2"),
        ("groupby_value_id", "1", "2"),
    ],
)
def test_period_normalization_preserves_non_year_numeric_series_identifiers(
    layout_field, older_value, newer_value
) -> None:
    older = _consumer_fact_row_for_period(2022, value=14_000_000_000_000)
    newer = _consumer_fact_row_for_period(2023, value=15_000_000_000_000)
    older["layout"][layout_field] = older_value
    newer["layout"][layout_field] = newer_value
    reference = LedgerTargetReference(
        name="ambiguous source tables",
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "adjusted_gross_income",
        },
        entity="tax_unit",
        measure="adjusted_gross_income",
        period=2023,
    )

    with pytest.raises(ValueError, match="multiple Ledger facts"):
        compile_ledger_target_references([older, newer], [reference], country="us")


def test__given_academic_year_record_sets__then_latest_source_period_is_used() -> None:
    """The SLC series key one record set per academic year (…ay2023, …ay2024).

    The ay-prefixed token must normalize away like ty/fy tokens do, so the
    per-year record sets collapse to one period-invariant series and the
    resolver can take the latest fact at or before the target period instead
    of refusing with multi_fact.
    """
    reference = LedgerTargetReference(
        name="latest maintenance-loan recipients",
        ledger_selector={
            "source_name": "slc",
            "source_concept": "slc.maintenance_loan_recipients",
            "geography_level": "country",
            "geography_id": "E92000001",
        },
        entity="person",
        measure="slc/maintenance_loan_recipients",
        period=2025,
        family="slc_student_support",
    )
    older = _consumer_fact_row(
        aggregate_fact_key="ledger.aggregate_fact.v2:slc-2023",
        legacy_fact_key="ledger.fact.v1:slc-2023",
        value=1_100_000,
        source={"source_name": "slc"},
        observed_measure={
            "source_name": "slc",
            "source_measure_id": "maintenance_loan_recipients",
            "source_concept": "slc.maintenance_loan_recipients",
            "unit": "count",
        },
        period={"type": "academic_year", "value": 2023},
        geography={"level": "country", "id": "E92000001"},
        entity={"name": "person"},
        dimensions={},
        layout={
            "record_set_id": "slc.support.table_3a.recipients.ay2023",
            "groupby_dimension": "slc.support_line",
            "groupby_value_id": "maintenance_loan",
            "measure_id": "maintenance_loan_recipients",
        },
    )
    newer = _consumer_fact_row(
        **{
            **older,
            "aggregate_fact_key": "ledger.aggregate_fact.v2:slc-2024",
            "legacy_fact_key": "ledger.fact.v1:slc-2024",
            "value": 1_159_761,
            "period": {"type": "academic_year", "value": 2024},
            "layout": {
                "record_set_id": "slc.support.table_3a.recipients.ay2024",
                "groupby_dimension": "slc.support_line",
                "groupby_value_id": "maintenance_loan",
                "measure_id": "maintenance_loan_recipients",
            },
        }
    )

    registry = compile_ledger_target_references(
        [older, newer], [reference], country="uk"
    )

    assert registry.specs[0].value == 1_159_761


def test__given_year_prefixed_record_sets__then_latest_source_period_is_used() -> None:
    older = _consumer_fact_row_for_period(2024, value=95_031)
    newer = _consumer_fact_row_for_period(2025, value=85_629)
    older["layout"]["record_set_id"] = "dfe.release2026.year2024.early_learning"
    newer["layout"]["record_set_id"] = "dfe.release2026.year2025.early_learning"
    reference = LedgerTargetReference(
        name="latest DfE childcare count",
        ledger_selector={"source_name": "irs_soi"},
        entity="person",
        measure="person_count",
        period=2025,
    )

    registry = compile_ledger_target_references(
        [older, newer], [reference], country="uk"
    )

    assert registry.specs[0].value == 85_629


def test__given_one_difference_fact_per_operand__then_difference_compiles() -> None:
    minuend = _consumer_fact_row_for_period(2025, value=775_994)
    subtrahend = _consumer_fact_row_for_period(2025, value=379_029)
    minuend["dimensions"] = {"entitlement_type": "Universal"}
    subtrahend["dimensions"] = {"entitlement_type": "Working parents"}
    reference = LedgerTargetReference(
        name="universal-only childcare",
        ledger_selector={"source_name": "irs_soi"},
        value_operation="difference",
        value_operands=(
            {
                "role": "minuend",
                "dimension_values": {"entitlement_type": "Universal"},
            },
            {
                "role": "subtrahend",
                "dimension_values": {"entitlement_type": "Working parents"},
            },
        ),
        entity="person",
        measure="person_count",
        period=2025,
    )

    registry = compile_ledger_target_references(
        [minuend, subtrahend], [reference], country="uk"
    )

    assert registry.specs[0].value == 396_965
    assert registry.specs[0].metadata["ledger_value_formula"] == (
        "minuend - subtrahend"
    )
    assert json.loads(registry.specs[0].metadata["ledger_member_fact_keys"]) == [
        minuend["aggregate_fact_key"],
        subtrahend["aggregate_fact_key"],
    ]


@pytest.mark.parametrize(
    ("minuend_value", "subtrahend_value"),
    [(1.0, 2.0), (1e308, -1e308)],
)
def test__given_invalid_difference__then_compilation_refuses_it(
    minuend_value: float, subtrahend_value: float
) -> None:
    minuend = _consumer_fact_row_for_period(2025, value=minuend_value)
    subtrahend = _consumer_fact_row_for_period(2025, value=subtrahend_value)
    minuend["dimensions"] = {"role": "whole"}
    subtrahend["dimensions"] = {"role": "part"}
    reference = LedgerTargetReference(
        name="invalid difference",
        ledger_selector={"source_name": "irs_soi"},
        value_operation="difference",
        value_operands=(
            {"role": "minuend", "dimension_values": {"role": "whole"}},
            {"role": "subtrahend", "dimension_values": {"role": "part"}},
        ),
        entity="person",
        measure="person_count",
        period=2025,
    )

    with pytest.raises(ValueError, match="difference produced invalid value"):
        compile_ledger_target_references(
            [minuend, subtrahend], [reference], country="uk"
        )


def test__given_difference_operands_at_different_periods__then_compilation_fails() -> (
    None
):
    minuend = _consumer_fact_row_for_period(2025, value=10.0)
    subtrahend = _consumer_fact_row_for_period(2024, value=2.0)
    minuend["dimensions"] = {"role": "whole"}
    subtrahend["dimensions"] = {"role": "part"}
    reference = LedgerTargetReference(
        name="period-mismatched difference",
        ledger_selector={"source_name": "irs_soi"},
        value_operation="difference",
        value_operands=(
            {"role": "minuend", "dimension_values": {"role": "whole"}},
            {"role": "subtrahend", "dimension_values": {"role": "part"}},
        ),
        entity="person",
        measure="person_count",
        period=2025,
    )

    with pytest.raises(ValueError, match="same latest period"):
        compile_ledger_target_references(
            [minuend, subtrahend], [reference], country="uk"
        )


def test__given_sum_member_shortfall__then_compilation_fails_loudly() -> None:
    only_member = _consumer_fact_row_for_period(2025, value=10.0)
    reference = LedgerTargetReference(
        name="guarded sum",
        ledger_selector={"source_name": "irs_soi"},
        value_operation="sum",
        expected_member_count=2,
        entity="person",
        measure="person_count",
        period=2025,
    )

    with pytest.raises(ValueError, match="expected 2 members.*resolved 1"):
        compile_ledger_target_references([only_member], [reference], country="uk")


def test__given_identifier_bypasses_selector__then_entity_pin_still_applies() -> None:
    fact = _consumer_fact_row_for_period(2025, value=10.0)
    fact["entity"] = {"name": "government"}
    reference = LedgerTargetReference(
        name="entity-guarded reference",
        ledger_fact_key=fact["aggregate_fact_key"],
        ledger_selector={"entity_name": "person"},
        entity="person",
        measure="person_count",
        period=2025,
    )

    with pytest.raises(ValueError, match="requires entity_name 'person'"):
        compile_ledger_target_references([fact], [reference], country="uk")


def test__given_selector_matches_future_year__then_latest_eligible_period_is_used() -> (
    None
):
    # Given
    reference = LedgerTargetReference(
        name="latest eligible SOI AGI total",
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "adjusted_gross_income",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "tax_unit",
            "layout_groupby_value_id": "all",
        },
        entity="tax_unit",
        measure="adjusted_gross_income",
        period=2024,
        family="irs_soi",
    )

    # When
    registry = compile_ledger_target_references(
        [
            _consumer_fact_row_for_period(2023, value=15_000_000_000_000),
            _consumer_fact_row_for_period(2025, value=17_000_000_000_000),
        ],
        [reference],
        country="us",
    )

    # Then
    spec = registry.specs[0]
    assert spec.value == 15_000_000_000_000
    assert (
        spec.metadata["ledger_source_record_id"]
        == "irs_soi.ty2023.table_1_1.all.adjusted_gross_income"
    )


def test__given_selector_matches_future_month__then_latest_eligible_period_is_used() -> (
    None
):
    # Given
    reference = LedgerTargetReference(
        name="latest eligible Medicaid enrollment",
        ledger_selector={
            "source_name": "cms_medicaid",
            "source_measure_id": "total_medicaid_chip_enrollment",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "person",
            "layout_groupby_value_id": "total_medicaid_chip_enrollment",
        },
        entity="person",
        measure="total_medicaid_chip_enrollment",
        period=2024,
        family="cms_medicaid",
    )

    # When
    registry = compile_ledger_target_references(
        [
            _monthly_consumer_fact_row("2024-12", value=80_000_000),
            _monthly_consumer_fact_row("2025-12", value=82_000_000),
        ],
        [reference],
        country="us",
    )

    # Then
    spec = registry.specs[0]
    assert spec.value == 80_000_000
    assert (
        spec.metadata["ledger_source_record_id"]
        == "cms_medicaid.month2024_12.us.total_medicaid_chip_enrollment"
    )


def test__given_selector_matches_multiple_eligible_months__then_latest_month_is_used() -> (
    None
):
    # Given
    reference = LedgerTargetReference(
        name="latest eligible Medicaid enrollment",
        ledger_selector={
            "source_name": "cms_medicaid",
            "source_measure_id": "total_medicaid_chip_enrollment",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "person",
            "layout_groupby_value_id": "total_medicaid_chip_enrollment",
        },
        entity="person",
        measure="total_medicaid_chip_enrollment",
        period=2024,
        family="cms_medicaid",
    )

    # When
    registry = compile_ledger_target_references(
        [
            _monthly_consumer_fact_row("2024-11", value=79_000_000),
            _monthly_consumer_fact_row("2024-12", value=80_000_000),
        ],
        [reference],
        country="us",
    )

    # Then
    spec = registry.specs[0]
    assert spec.value == 80_000_000
    assert (
        spec.metadata["ledger_source_record_id"]
        == "cms_medicaid.month2024_12.us.total_medicaid_chip_enrollment"
    )


class TestLedgerSelectorExtensions:
    @pytest.mark.parametrize(
        ("actual", "expected", "equal"),
        [
            (LexicalFloat("0.1"), 0.1, True),
            (0.1, LexicalFloat("0.1"), True),
            (LexicalFloat("0.1"), LexicalFloat("0.10"), True),
            (1, 1.0, False),
            (1.0, 1, False),
            (True, 1, False),
            (1, True, False),
            (True, 1.0, False),
            (1.0, True, False),
            (LexicalFloat("1.0"), 1, False),
            (1, LexicalFloat("1.0"), False),
            (LexicalFloat("1.0"), True, False),
            (True, LexicalFloat("1.0"), False),
        ],
    )
    def test_strict_scalar_equal_treats_lexical_floats_as_floats(
        self, actual, expected, equal
    ) -> None:
        assert _strict_scalar_equal(actual, expected) is equal

    @pytest.mark.parametrize("lexical_floats", [False, True])
    def test_float_dimension_pin_compiles_loaded_fact(
        self, tmp_path, lexical_floats
    ) -> None:
        facts_path = tmp_path / "consumer_facts.jsonl"
        facts_path.write_text(
            json.dumps(_consumer_fact_row(dimensions={"band": 0.1})) + "\n"
        )
        artifact = load_ledger_consumer_artifact(
            facts_path, lexical_floats=lexical_floats
        )
        dimension = artifact.facts[0]["dimensions"]["band"]
        assert type(dimension) is (LexicalFloat if lexical_floats else float)
        reference = LedgerTargetReference(
            name="float dimension selector",
            ledger_selector={"dimension_values": {"band": 0.1}},
            entity="tax_unit",
            measure="adjusted_gross_income",
            period=2023,
            family="irs_soi",
        )

        (target,) = compile_ledger_target_references(
            artifact.facts, [reference], country="us"
        ).specs

        assert target.name == reference.name
        assert target.value == artifact.facts[0]["value"]

    def test_dimension_values_use_strict_typed_equality(self) -> None:
        reference = LedgerTargetReference(
            name="typed dimension selector",
            ledger_selector={"dimension_values": {"band": "5"}},
            entity="tax_unit",
            measure="adjusted_gross_income",
            period=2023,
            family="irs_soi",
        )

        with pytest.raises(ValueError, match="did not match a Ledger fact selector"):
            compile_ledger_target_references(
                [_consumer_fact_row(dimensions={"band": 5})],
                [reference],
                country="us",
            )

    def test_dimension_values_accept_list_membership(self) -> None:
        reference = LedgerTargetReference(
            name="list dimension selector",
            ledger_selector={"dimension_values": {"band": ["A", "B"]}},
            entity="tax_unit",
            measure="adjusted_gross_income",
            period=2023,
            family="irs_soi",
        )

        registry = compile_ledger_target_references(
            [_consumer_fact_row(dimensions={"band": "B"})],
            [reference],
            country="us",
        )

        assert registry.specs[0].name == "list dimension selector"

    def test_dimension_values_require_present_dimension(self) -> None:
        reference = LedgerTargetReference(
            name="missing dimension selector",
            ledger_selector={"dimension_values": {"band": "A"}},
            entity="tax_unit",
            measure="adjusted_gross_income",
            period=2023,
            family="irs_soi",
        )

        with pytest.raises(ValueError, match="did not match a Ledger fact selector"):
            compile_ledger_target_references(
                [_consumer_fact_row(dimensions={"income_range": "all"})],
                [reference],
                country="us",
            )

    def test_empty_membership_list_raises_instead_of_matching_nothing(self) -> None:
        reference = LedgerTargetReference(
            name="empty membership selector",
            ledger_selector={"source_measure_id": []},
            entity="tax_unit",
            measure="adjusted_gross_income",
            period=2023,
            family="irs_soi",
        )

        with pytest.raises(ValueError, match="empty list"):
            compile_ledger_target_references(
                [_consumer_fact_row()],
                [reference],
                country="us",
            )

    def test_empty_dimension_values_pin_list_raises(self) -> None:
        reference = LedgerTargetReference(
            name="empty pin list selector",
            ledger_selector={"dimension_values": {"band": []}},
            entity="tax_unit",
            measure="adjusted_gross_income",
            period=2023,
            family="irs_soi",
        )

        with pytest.raises(ValueError, match="empty pin"):
            compile_ledger_target_references(
                [_consumer_fact_row(dimensions={"band": "A"})],
                [reference],
                country="us",
            )

    def test_empty_dimensions_list_matches_dimensionless_fact(self) -> None:
        reference = LedgerTargetReference(
            name="dimensionless selector",
            ledger_selector={"dimensions": []},
            entity="tax_unit",
            measure="adjusted_gross_income",
            period=2023,
            family="irs_soi",
        )

        registry = compile_ledger_target_references(
            [_consumer_fact_row(dimensions={})],
            [reference],
            country="us",
        )

        assert registry.specs[0].name == "dimensionless selector"

    def test_dimensions_list_matches_exact_name_set_order_insensitively(self) -> None:
        fact = _consumer_fact_row(dimensions={"band": "A", "sex": "all"})
        reference = LedgerTargetReference(
            name="dimension-name selector",
            ledger_selector={"dimensions": ["sex", "band"]},
            entity="tax_unit",
            measure="adjusted_gross_income",
            period=2023,
            family="irs_soi",
        )
        missing_name = LedgerTargetReference(
            name="partial dimension-name selector",
            ledger_selector={"dimensions": ["band"]},
            entity="tax_unit",
            measure="adjusted_gross_income",
            period=2023,
            family="irs_soi",
        )

        registry = compile_ledger_target_references([fact], [reference], country="us")
        with pytest.raises(ValueError, match="did not match a Ledger fact selector"):
            compile_ledger_target_references([fact], [missing_name], country="us")

        assert registry.specs[0].name == "dimension-name selector"

    def test_chronicle_layout_aliases_match_fact_layout(self) -> None:
        reference = LedgerTargetReference(
            name="layout alias selector",
            ledger_selector={
                "record_set_id": "irs_soi.ty2023.table_1_1",
                "groupby_dimension": "us:statutes/26/62#adjusted_gross_income",
            },
            entity="tax_unit",
            measure="adjusted_gross_income",
            period=2023,
            family="irs_soi",
        )

        registry = compile_ledger_target_references(
            [_consumer_fact_row()],
            [reference],
            country="us",
        )

        assert registry.specs[0].name == "layout alias selector"

    def test_scalar_selector_accepts_list_expected_values(self) -> None:
        reference = LedgerTargetReference(
            name="list source measure selector",
            ledger_selector={
                "source_measure_id": ["total_tax", "adjusted_gross_income"],
            },
            entity="tax_unit",
            measure="adjusted_gross_income",
            period=2023,
            family="irs_soi",
        )

        registry = compile_ledger_target_references(
            [_consumer_fact_row()],
            [reference],
            country="us",
        )

        assert registry.specs[0].name == "list source measure selector"

    def test_us_mapping_dimensions_keep_subset_semantics(self) -> None:
        reference = LedgerTargetReference(
            name="mapping dimensions selector",
            ledger_selector={"dimensions": {"income_range": "all"}},
            entity="tax_unit",
            measure="adjusted_gross_income",
            period=2023,
            family="irs_soi",
        )

        registry = compile_ledger_target_references(
            [_consumer_fact_row()],
            [reference],
            country="us",
        )

        assert registry.specs[0].name == "mapping dimensions selector"

    @pytest.mark.parametrize(
        ("older_record_set_id", "newer_record_set_id", "older_period", "newer_period"),
        [
            (
                "obr.fy2024_25.tax_receipts",
                "obr.fy2025_26.tax_receipts",
                "2024-25",
                "2025-26",
            ),
            (
                "obr.ty2024_25.tax_receipts",
                "obr.ty2025_26.tax_receipts",
                "2024-25",
                "2025-26",
            ),
            (
                "obr.cy2024_25.tax_receipts",
                "obr.cy2025_26.tax_receipts",
                "2024-25",
                "2025-26",
            ),
            (
                "ons.2024_2025.population",
                "ons.2025_2026.population",
                "2024_2025",
                "2025_2026",
            ),
            ("isc.census_2023.pupils", "isc.census_2024.pupils", 2023, 2024),
            ("ons.dec2023.population", "ons.dec2024.population", "2023-12", "2024-12"),
            (
                "dfe.pse_march2025.pupils",
                "dfe.pse_march2026.pupils",
                "2025-03",
                "2026-03",
            ),
            (
                "ons.families_households_2024.table7",
                "ons.families_households_2025.table7",
                2024,
                2025,
            ),
            (
                "voa.apr2023_mar2024.stock",
                "voa.apr2024_mar2025.stock",
                "2023-04",
                "2024-04",
            ),
        ],
    )
    def test_period_tokens_collapse_across_uk_record_set_spellings(
        self,
        older_record_set_id: str,
        newer_record_set_id: str,
        older_period: int | str,
        newer_period: int | str,
    ) -> None:
        older = _consumer_fact_row(
            aggregate_fact_key="ledger.aggregate_fact.v2:older",
            legacy_fact_key="ledger.fact.v1:older",
            lineage={"source_record_id": f"{older_record_set_id}.all.population"},
            period={"type": "year", "value": older_period},
            value=1.0,
            source={"source_name": "ons"},
            observed_measure={
                "source_name": "ons",
                "source_measure_id": "population",
                "source_concept": "ons.population",
                "unit": "people",
            },
            geography={"level": "country", "id": "K02000001"},
            entity={"name": "person"},
            layout={
                "record_set_id": older_record_set_id,
                "groupby_dimension": "population",
                "groupby_value_id": "all",
                "measure_id": "population",
            },
        )
        newer = _consumer_fact_row(
            **{
                **older,
                "aggregate_fact_key": "ledger.aggregate_fact.v2:newer",
                "legacy_fact_key": "ledger.fact.v1:newer",
                "lineage": {
                    "source_record_id": f"{newer_record_set_id}.all.population"
                },
                "period": {"type": "year", "value": newer_period},
                "value": 2.0,
                "layout": {
                    "record_set_id": newer_record_set_id,
                    "groupby_dimension": "population",
                    "groupby_value_id": "all",
                    "measure_id": "population",
                },
            }
        )
        reference = LedgerTargetReference(
            name="latest UK population",
            ledger_selector={
                "source_name": "ons",
                "source_measure_id": "population",
                "geography_id": "K02000001",
                "entity_name": "person",
                "layout_groupby_value_id": "all",
            },
            entity="person",
            measure="population",
            period=2026,
            family="ons",
        )

        registry = compile_ledger_target_references(
            [older, newer], [reference], country="uk"
        )

        assert registry.specs[0].value == 2.0


def test__given_selector_matches_only_future_year__then_compilation_fails() -> None:
    # Given
    reference = LedgerTargetReference(
        name="latest eligible SOI AGI total",
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "adjusted_gross_income",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "tax_unit",
            "layout_groupby_value_id": "all",
        },
        entity="tax_unit",
        measure="adjusted_gross_income",
        period=2024,
        family="irs_soi",
    )

    # When / Then
    with pytest.raises(ValueError, match="at or before target period"):
        compile_ledger_target_references(
            [_consumer_fact_row_for_period(2025, value=17_000_000_000_000)],
            [reference],
            country="us",
        )


def test__given_selector_matches_only_unparseable_period__then_compilation_fails() -> (
    None
):
    reference = LedgerTargetReference(
        name="unparseable SOI AGI total",
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "adjusted_gross_income",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "tax_unit",
            "layout_groupby_value_id": "all",
        },
        entity="tax_unit",
        measure="adjusted_gross_income",
        period=2024,
        family="irs_soi",
    )

    with pytest.raises(ValueError, match="at or before target period"):
        compile_ledger_target_references(
            [
                _consumer_fact_row(
                    aggregate_fact_key="ledger.aggregate_fact.v2:unknown-period",
                    period={"type": "source", "value": "current"},
                )
            ],
            [reference],
            country="us",
        )


def test__given_aggregation_method_selector__then_compilation_fails() -> None:
    # Given
    reference = LedgerTargetReference(
        name="no aggregation selector",
        ledger_selector={"aggregation_method": "sum"},
        entity="tax_unit",
        measure="adjusted_gross_income",
    )

    # When / Then
    with pytest.raises(
        ValueError,
        match="Unsupported Ledger fact selector field 'aggregation_method'",
    ):
        compile_ledger_target_references(
            [_consumer_fact_row()],
            [reference],
            country="us",
        )


@pytest.mark.parametrize("measure", [None, ""])
def test__given_non_count_reference_without_measure__then_compilation_fails(
    measure,
) -> None:
    # Given
    reference = LedgerTargetReference(
        name="missing measure target",
        ledger_fact_key="ledger.aggregate_fact.v2:abc123",
        entity="tax_unit",
        measure=measure,
    )

    # When / Then
    with pytest.raises(ValueError, match="measure is required"):
        compile_ledger_target_references(
            [_consumer_fact_row()], [reference], country="us"
        )


def test__given_reference_identifiers_match_different_facts__then_compilation_fails() -> (
    None
):
    # Given
    first = _consumer_fact_row()
    second = _consumer_fact_row(
        aggregate_fact_key="ledger.aggregate_fact.v2:def456",
        legacy_fact_key="ledger.fact.v1:def456",
        lineage={"source_record_id": "irs_soi.ty2023.table_1_1.all.total_tax"},
    )
    reference = LedgerTargetReference(
        name="inconsistent reference",
        ledger_fact_key="ledger.aggregate_fact.v2:abc123",
        ledger_source_record_id="irs_soi.ty2023.table_1_1.all.total_tax",
        entity="tax_unit",
        measure="adjusted_gross_income",
    )

    # When / Then
    with pytest.raises(ValueError, match="resolve to different Ledger facts"):
        compile_ledger_target_references([first, second], [reference], country="us")


def test__given_sum_reference_matches_same_vintage_facts__then_values_sum() -> None:
    first = _consumer_fact_row_for_period(2023, value=100.0)
    first["aggregate_fact_key"] = "ledger.aggregate_fact.v2:first"
    first["layout"]["groupby_value_id"] = "first"
    first["dimensions"] = {"band": "first"}
    second = _consumer_fact_row_for_period(2023, value=250.0)
    second["aggregate_fact_key"] = "ledger.aggregate_fact.v2:second"
    second["layout"]["groupby_value_id"] = "second"
    second["dimensions"] = {"band": "second"}
    reference = LedgerTargetReference(
        name="summed bands",
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "adjusted_gross_income",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "tax_unit",
        },
        value_operation="sum",
        entity="tax_unit",
        measure="adjusted_gross_income",
        period=2024,
        family="irs_soi",
    )

    registry = compile_ledger_target_references(
        [first, second], [reference], country="us"
    )

    spec = registry.specs[0]
    assert spec.value == 350.0
    assert spec.metadata["ledger_member_fact_count"] == "2"
    assert json.loads(spec.metadata["ledger_member_fact_keys"]) == [
        "ledger.aggregate_fact.v2:first",
        "ledger.aggregate_fact.v2:second",
    ]
    assert spec.metadata["ledger_fact_key"] == "ledger.aggregate_fact.v2:second"
    assert spec.metadata["ledger_fact_period"] == "2023"
    assert spec.metadata["ledger_value_operation"] == "sum"


def test__given_sum_reference_matches_two_vintages__then_latest_partition_wins() -> (
    None
):
    old_first = _consumer_fact_row_for_period(2022, value=10.0)
    old_first["aggregate_fact_key"] = "ledger.aggregate_fact.v2:old-first"
    old_first["layout"]["groupby_value_id"] = "first"
    old_first["dimensions"] = {"band": "first"}
    old_second = _consumer_fact_row_for_period(2022, value=20.0)
    old_second["aggregate_fact_key"] = "ledger.aggregate_fact.v2:old-second"
    old_second["layout"]["groupby_value_id"] = "second"
    old_second["dimensions"] = {"band": "second"}
    new_first = _consumer_fact_row_for_period(2023, value=100.0)
    new_first["aggregate_fact_key"] = "ledger.aggregate_fact.v2:new-first"
    new_first["layout"]["groupby_value_id"] = "first"
    new_first["dimensions"] = {"band": "first"}
    new_second = _consumer_fact_row_for_period(2023, value=200.0)
    new_second["aggregate_fact_key"] = "ledger.aggregate_fact.v2:new-second"
    new_second["layout"]["groupby_value_id"] = "second"
    new_second["dimensions"] = {"band": "second"}
    reference = LedgerTargetReference(
        name="latest summed bands",
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "adjusted_gross_income",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "tax_unit",
        },
        value_operation="sum",
        entity="tax_unit",
        measure="adjusted_gross_income",
        period=2024,
        family="irs_soi",
    )

    registry = compile_ledger_target_references(
        [old_first, old_second, new_first, new_second],
        [reference],
        country="us",
    )

    spec = registry.specs[0]
    assert spec.value == 300.0
    assert spec.metadata["ledger_member_fact_count"] == "2"
    assert "old-first" not in spec.metadata["ledger_member_fact_keys"]
    assert "new-first" in spec.metadata["ledger_member_fact_keys"]


def test__given_selector_uses_record_set_spec_id__then_layout_spec_id_matches() -> None:
    row = _consumer_fact_row_for_period(2023, value=100.0)
    row["layout"]["record_set_spec_id"] = "irs_soi.table_1_1.v1"
    other = _consumer_fact_row_for_period(2023, value=250.0)
    other["aggregate_fact_key"] = "ledger.aggregate_fact.v2:other-spec"
    other["layout"]["record_set_spec_id"] = "irs_soi.table_1_2.v1"
    reference = LedgerTargetReference(
        name="spec selected",
        ledger_selector={
            "source_name": "irs_soi",
            "record_set_spec_id": "irs_soi.table_1_1.v1",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "tax_unit",
        },
        entity="tax_unit",
        measure="adjusted_gross_income",
        period=2024,
        family="irs_soi",
    )

    registry = compile_ledger_target_references([other, row], [reference], country="us")

    spec = registry.specs[0]
    assert spec.value == 100.0
    assert spec.metadata["ledger_layout_record_set_spec_id"] == "irs_soi.table_1_1.v1"
    assert spec.metadata["ledger_selector_record_set_spec_id"] == (
        "irs_soi.table_1_1.v1"
    )


def test__given_count_x_mean_reference__then_amount_multiplies_ordered_members() -> (
    None
):
    count = _spi_area_fact(
        "employment_income_count",
        value=25.0,
        aggregation="sum",
        fact_key="ledger.aggregate_fact.v2:employment-count",
    )
    mean = _spi_area_fact(
        "employment_income_mean",
        value=40_000.0,
        aggregation="mean",
        fact_key="ledger.aggregate_fact.v2:employment-mean",
    )
    reference = LedgerTargetReference(
        name="employment amount",
        ledger_selector={
            "source_name": "hmrc",
            "source_measure_id": [
                "employment_income_count",
                "employment_income_mean",
            ],
            "record_set_spec_id": "uk.local_geography.spi_income.by_constituency.v1",
            "geography_level": "constituency",
            "geography_id": "E14000001",
            "entity_name": "person",
        },
        value_operation="count_x_mean",
        entity="person",
        measure="hmrc/employment_income/amount",
        period=2025,
        family="hmrc",
    )

    registry = compile_ledger_target_references(
        [mean, count], [reference], country="uk"
    )

    spec = registry.specs[0]
    assert spec.value == 1_000_000.0
    assert spec.metadata["ledger_value_operation"] == "count_x_mean"
    assert spec.metadata["ledger_member_fact_count"] == "2"
    assert json.loads(spec.metadata["ledger_member_fact_keys"]) == [
        "ledger.aggregate_fact.v2:employment-count",
        "ledger.aggregate_fact.v2:employment-mean",
    ]
    assert (
        spec.metadata["ledger_fact_key"] == "ledger.aggregate_fact.v2:employment-mean"
    )


def test__given_count_x_mean_reference_without_pair__then_refuses() -> None:
    count = _spi_area_fact(
        "employment_income_count",
        value=25.0,
        aggregation="sum",
        fact_key="ledger.aggregate_fact.v2:employment-count",
    )
    reference = LedgerTargetReference(
        name="employment amount",
        ledger_selector={
            "source_name": "hmrc",
            "source_measure_id": [
                "employment_income_count",
                "employment_income_mean",
            ],
            "record_set_spec_id": "uk.local_geography.spi_income.by_constituency.v1",
            "geography_level": "constituency",
            "geography_id": "E14000001",
            "entity_name": "person",
        },
        value_operation="count_x_mean",
        entity="person",
        measure="hmrc/employment_income/amount",
        period=2025,
        family="hmrc",
    )

    with pytest.raises(ValueError, match="exactly one count fact and one mean fact"):
        compile_ledger_target_references([count], [reference], country="uk")


def test__given_calendar_year_average_reference__then_monthly_mean_compiles() -> None:
    rows = [
        _monthly_consumer_fact_row("2025-04", value=6_380_000.0),
        *(
            _monthly_consumer_fact_row(f"2025-{month:02d}", value=6_600_000.0)
            for month in range(5, 9)
        ),
        *(
            _monthly_consumer_fact_row(f"2025-{month:02d}", value=6_960_000.0)
            for month in range(9, 12)
        ),
        _monthly_consumer_fact_row("2025-12", value=7_170_000.0),
    ]
    reference = LedgerTargetReference(
        name="calendar average enrollment",
        ledger_selector={
            "source_name": "cms_medicaid",
            "source_measure_id": "total_medicaid_chip_enrollment",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "person",
        },
        value_operation="calendar_year_average",
        entity="person",
        measure="total_medicaid_chip_enrollment",
        period=2025,
        family="cms_medicaid",
    )

    registry = compile_ledger_target_references(rows, [reference], country="us")

    spec = registry.specs[0]
    assert spec.value == pytest.approx(
        (6_380_000.0 + 4 * 6_600_000.0 + 3 * 6_960_000.0 + 7_170_000.0) / 9
    )
    assert spec.metadata["ledger_member_fact_count"] == "9"
    assert json.loads(spec.metadata["ledger_member_fact_keys"])[-1] == (
        "ledger.aggregate_fact.v2:medicaid-2025_12"
    )
    assert spec.metadata["ledger_fact_key"] == (
        "ledger.aggregate_fact.v2:medicaid-2025_12"
    )
    assert spec.metadata["ledger_fact_period"] == "2025-12"
    assert spec.metadata["ledger_value_operation"] == "calendar_year_average"


def test__given_latest_plateau_reference__then_latest_equal_month_run_wins() -> None:
    rows = [
        _monthly_consumer_fact_row("2025-04", value=6_380_000.0),
        *(
            _monthly_consumer_fact_row(f"2025-{month:02d}", value=6_600_000.0)
            for month in range(5, 9)
        ),
        *(
            _monthly_consumer_fact_row(f"2025-{month:02d}", value=6_960_000.0)
            for month in range(9, 12)
        ),
        _monthly_consumer_fact_row("2025-12", value=7_170_000.0),
        _monthly_consumer_fact_row("2026-01", value=7_170_000.0),
        _monthly_consumer_fact_row("2026-02", value=7_170_000.0),
    ]
    reference = LedgerTargetReference(
        name="latest plateau enrollment",
        ledger_selector={
            "source_name": "cms_medicaid",
            "source_measure_id": "total_medicaid_chip_enrollment",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "person",
        },
        value_operation="latest_plateau",
        entity="person",
        measure="total_medicaid_chip_enrollment",
        period=2026,
        family="cms_medicaid",
    )

    registry = compile_ledger_target_references(rows, [reference], country="us")

    spec = registry.specs[0]
    assert spec.value == 7_170_000.0
    assert spec.metadata["ledger_member_fact_count"] == "3"
    assert json.loads(spec.metadata["ledger_member_fact_keys"]) == [
        "ledger.aggregate_fact.v2:medicaid-2025_12",
        "ledger.aggregate_fact.v2:medicaid-2026_01",
        "ledger.aggregate_fact.v2:medicaid-2026_02",
    ]
    assert spec.metadata["ledger_fact_key"] == (
        "ledger.aggregate_fact.v2:medicaid-2026_02"
    )
    assert spec.metadata["ledger_fact_period"] == "2026-02"
    assert spec.metadata["ledger_value_operation"] == "latest_plateau"


def test__given_month_operation_matches_non_month_fact__then_refuses_mixing() -> None:
    monthly = _monthly_consumer_fact_row("2025-04", value=6_380_000.0)
    annual = _monthly_consumer_fact_row("2025-05", value=6_600_000.0)
    annual["period"] = {"type": "tax_year", "value": 2025}
    reference = LedgerTargetReference(
        name="invalid calendar average enrollment",
        ledger_selector={
            "source_name": "cms_medicaid",
            "source_measure_id": "total_medicaid_chip_enrollment",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "person",
        },
        value_operation="calendar_year_average",
        entity="person",
        measure="total_medicaid_chip_enrollment",
        period=2025,
        family="cms_medicaid",
    )

    with pytest.raises(ValueError, match="requires monthly Ledger facts"):
        compile_ledger_target_references([monthly, annual], [reference], country="us")


def test__given_identity_reference_matches_multiple_facts__then_still_fails() -> None:
    first = _consumer_fact_row_for_period(2023, value=100.0)
    first["aggregate_fact_key"] = "ledger.aggregate_fact.v2:first"
    first["layout"]["groupby_value_id"] = "first"
    second = _consumer_fact_row_for_period(2023, value=250.0)
    second["aggregate_fact_key"] = "ledger.aggregate_fact.v2:second"
    second["layout"]["groupby_value_id"] = "second"
    reference = LedgerTargetReference(
        name="ambiguous bands",
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "adjusted_gross_income",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "tax_unit",
        },
        entity="tax_unit",
        measure="adjusted_gross_income",
        period=2024,
        family="irs_soi",
    )

    with pytest.raises(ValueError, match="matched multiple Ledger facts"):
        compile_ledger_target_references([first, second], [reference], country="us")


def test__given_lineage_only_metadata_diff__then_parity_report_names_full_digest() -> (
    None
):
    # Given
    expected = TargetRegistry(
        [
            TargetSpec(
                name="agi",
                entity="tax_unit",
                measure="adjusted_gross_income",
                value=100.0,
                source="source",
            )
        ],
        country="us",
    )
    actual = TargetRegistry(
        [
            TargetSpec(
                name="agi",
                entity="tax_unit",
                measure="adjusted_gross_income",
                value=100.0,
                source="source",
                metadata={"ledger_fact_key": "fact"},
            )
        ],
        country="us",
    )

    # When
    report = ledger_target_registry_parity_report(expected, actual)

    # Then
    assert not report.passed
    assert any(
        "full target registry digest differs" in line for line in report.failures
    )
    assert (
        report.details["expected_calibration_digest"]
        == report.details["actual_calibration_digest"]
    )
    assert asdict(expected.specs[0]) != asdict(actual.specs[0])


def test__given_domain_scoped_fact_without_filter_mapping__then_it_is_unsupported() -> (
    None
):
    # Given
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        }
    )

    # When
    selection = select_ledger_targets([_ledger_fact()], mapping)

    # Then
    assert not selection.specs
    assert selection.unsupported[0].reason == "missing_model_filter_mapping"


def test__given_domain_scoped_fact_with_domain_filter__then_target_uses_filter() -> (
    None
):
    # Given
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        },
        filter_by_domain={"all_individual_income_tax_returns": "is_tax_return"},
    )

    # When
    selection = select_ledger_targets([_ledger_fact()], mapping)

    # Then
    assert not selection.unsupported
    assert selection.specs[0].filter == "is_tax_return"


def test__given_scoped_fact_without_filter_mapping__then_it_is_unsupported() -> None:
    # Given
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        }
    )
    fact = _ledger_fact(
        source_record_id="irs_soi.ty2023.table_1_1.under_1.adjusted_gross_income",
        filters={
            "income_range": "under_1",
            "filing_status": "all",
            "agi_upper_usd": 1,
        },
        constraints=[
            {
                "variable": "us:statutes/26/62#adjusted_gross_income",
                "operator": "<",
                "value": 1,
                "unit": "usd",
                "role": "filter",
            }
        ],
    )

    # When
    selection = select_ledger_targets([fact], mapping)

    # Then
    assert not selection.specs
    assert selection.unsupported[0].reason == "missing_model_filter_mapping"


def test__given_scoped_fact_with_only_domain_filter__then_it_is_unsupported() -> None:
    # Given
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        },
        filter_by_domain={"all_individual_income_tax_returns": "is_tax_return"},
    )
    fact = _ledger_fact(
        source_record_id="irs_soi.ty2023.table_1_1.under_1.adjusted_gross_income",
        filters={
            "income_range": "under_1",
            "filing_status": "all",
            "agi_upper_usd": 1,
        },
    )

    # When
    selection = select_ledger_targets([fact], mapping)

    # Then
    assert not selection.specs
    assert selection.unsupported[0].reason == "missing_model_filter_mapping"


def test__given_scoped_fact_with_filter_mapping__then_target_uses_filter() -> None:
    # Given
    source_record_id = "irs_soi.ty2023.table_1_1.under_1.adjusted_gross_income"
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        },
        filter_by_source_record_id={source_record_id: "agi_under_1"},
    )
    fact = _ledger_fact(
        source_record_id=source_record_id,
        domain="",
        filters={"income_range": "under_1", "filing_status": "all"},
    )

    # When
    selection = select_ledger_targets([fact], mapping)

    # Then
    assert not selection.unsupported
    assert selection.specs[0].filter == "agi_under_1"


def test__given_unmapped_ledger_fact__then_it_is_reported_as_unsupported() -> None:
    # Given
    mapping = LedgerTargetMapping()

    # When
    selection = select_ledger_targets([_ledger_fact()], mapping)

    # Then
    assert not selection.specs
    assert selection.unsupported[0].reason == "missing_model_measure_mapping"
    assert (
        selection.unsupported[0].source_record_id
        == "irs_soi.ty2023.table_1_1.all.adjusted_gross_income"
    )


def test__given_rate_fact__then_it_is_reported_as_unsupported() -> None:
    # Given
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        },
        filter_by_domain={"all_individual_income_tax_returns": "is_tax_return"},
    )
    fact = _ledger_fact(aggregation={"method": "rate"})

    # When
    selection = select_ledger_targets([fact], mapping)

    # Then
    assert not selection.specs
    assert selection.unsupported[0].reason == "unsupported_aggregation:rate"


def test__given_count_fact__then_it_is_reported_as_unsupported() -> None:
    # Given
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        },
        filter_by_domain={"all_individual_income_tax_returns": "is_tax_return"},
    )

    # When
    selection = select_ledger_targets(
        [_ledger_fact(aggregation={"method": "count"}, value=10)],
        mapping,
    )

    # Then
    assert not selection.specs
    assert selection.unsupported[0].reason == "unsupported_aggregation:count"


def test__given_hierarchy_profile__then_children_scale_to_parent() -> None:
    # Given
    registry = TargetRegistry(
        [
            _hierarchy_target(
                "al_01",
                value=30.0,
                geography_level="congressional_district",
                geography_id="5001900US0101",
                state_fips="01",
            ),
            _hierarchy_target(
                "al_02",
                value=70.0,
                geography_level="congressional_district",
                geography_id="5001900US0102",
                state_fips="01",
            ),
            _hierarchy_target(
                "al_state",
                value=200.0,
                geography_level="state",
                geography_id="0400000US01",
                state_fips="01",
            ),
        ],
        country="us",
    )

    # When
    reconciled = apply_ledger_target_profile(
        registry,
        _hierarchy_profile(),
        context={"apply_hierarchy": True},
    )

    # Then
    first, second, parent = reconciled.specs
    assert first.value == pytest.approx(60.0)
    assert second.value == pytest.approx(140.0)
    assert parent.value == pytest.approx(200.0)
    assert first.metadata["hierarchy_reconciliation_rule"] == "test_cd_to_state"
    assert first.metadata["hierarchy_raw_value"] == "30"
    assert first.metadata["hierarchy_child_sum_raw"] == "100"
    assert first.metadata["hierarchy_parent_value"] == "200"
    assert first.metadata["hierarchy_coverage_ratio"] == "0.5"
    assert first.metadata["hierarchy_reconciliation_factor"] == "2"
    assert first.metadata["hierarchy_parent_geography_id"] == "0400000US01"
    assert first.metadata["hierarchy_parent_key"] == "01"
    assert first.metadata["hierarchy_expected_child_count"] == "2"
    assert first.metadata["hierarchy_observed_child_count"] == "2"
    assert first.metadata["hierarchy_child_ids"] == "5001900US0101,5001900US0102"


def test__given_disabled_hierarchy_profile__then_children_are_unchanged() -> None:
    # Given
    registry = TargetRegistry(
        [
            _hierarchy_target(
                "al_01",
                value=30.0,
                geography_level="congressional_district",
                geography_id="5001900US0101",
                state_fips="01",
            ),
            _hierarchy_target(
                "al_state",
                value=200.0,
                geography_level="state",
                geography_id="0400000US01",
                state_fips="01",
            ),
        ],
        country="us",
    )

    # When
    reconciled = apply_ledger_target_profile(
        registry,
        _hierarchy_profile(),
        context={"apply_hierarchy": False},
    )

    # Then
    assert reconciled.specs[0].value == pytest.approx(30.0)
    assert "hierarchy_reconciliation_rule" not in reconciled.specs[0].metadata


def test__given_schema2_profile_without_hierarchy__then_registry_is_unchanged() -> None:
    registry = TargetRegistry(
        [
            _hierarchy_target(
                "be_population",
                value=11_500_000.0,
                geography_level="country",
                geography_id="BE",
            )
        ],
        country="be",
    )

    result = apply_ledger_target_profile(
        registry,
        {"schema_version": 2, "hierarchy_reconciliations": []},
    )

    assert result is registry


@pytest.mark.parametrize("schema_version", [True, 1.0])
def test__given_non_integer_target_profile_schema__then_profile_is_refused(
    schema_version,
) -> None:
    registry = TargetRegistry(
        [
            _hierarchy_target(
                "be_population",
                value=11_500_000.0,
                geography_level="country",
                geography_id="BE",
            )
        ],
        country="be",
    )

    with pytest.raises(ValueError, match="schema_version must be an integer"):
        apply_ledger_target_profile(
            registry,
            {"schema_version": schema_version, "hierarchy_reconciliations": []},
        )


def test__given_nonzero_parent_and_zero_children__then_hierarchy_fails() -> None:
    # Given
    registry = TargetRegistry(
        [
            _hierarchy_target(
                "al_01",
                value=0.0,
                geography_level="congressional_district",
                geography_id="5001900US0101",
                state_fips="01",
            ),
            _hierarchy_target(
                "al_02",
                value=0.0,
                geography_level="congressional_district",
                geography_id="5001900US0102",
                state_fips="01",
            ),
            _hierarchy_target(
                "al_state",
                value=200.0,
                geography_level="state",
                geography_id="0400000US01",
                state_fips="01",
            ),
        ],
        country="us",
    )

    # When / Then
    with pytest.raises(ValueError, match="zero-valued children to nonzero parent"):
        apply_ledger_target_profile(
            registry,
            _hierarchy_profile(),
            context={"apply_hierarchy": True},
        )


def test__given_incomplete_hierarchy_children__then_reconciliation_fails() -> None:
    # Given
    registry = TargetRegistry(
        [
            _hierarchy_target(
                "al_01",
                value=30.0,
                geography_level="congressional_district",
                geography_id="5001900US0101",
                state_fips="01",
            ),
            _hierarchy_target(
                "al_state",
                value=200.0,
                geography_level="state",
                geography_id="0400000US01",
                state_fips="01",
            ),
        ],
        country="us",
    )

    # When / Then
    with pytest.raises(ValueError, match="expected 2 child target"):
        apply_ledger_target_profile(
            registry,
            _hierarchy_profile(),
            context={"apply_hierarchy": True},
        )


def test__given_duplicate_hierarchy_child_ids__then_reconciliation_fails() -> None:
    # Given
    registry = TargetRegistry(
        [
            _hierarchy_target(
                "al_01a",
                value=30.0,
                geography_level="congressional_district",
                geography_id="5001900US0101",
                state_fips="01",
            ),
            _hierarchy_target(
                "al_01b",
                value=70.0,
                geography_level="congressional_district",
                geography_id="5001900US0101",
                state_fips="01",
            ),
            _hierarchy_target(
                "al_state",
                value=200.0,
                geography_level="state",
                geography_id="0400000US01",
                state_fips="01",
            ),
        ],
        country="us",
    )

    # When / Then
    with pytest.raises(ValueError, match="duplicate child ids"):
        apply_ledger_target_profile(
            registry,
            _hierarchy_profile(),
            context={"apply_hierarchy": True},
        )


def test__given_malformed_value__then_it_is_reported_as_unsupported() -> None:
    # Given
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        },
        filter_by_domain={"all_individual_income_tax_returns": "is_tax_return"},
    )

    # When
    selection = select_ledger_targets([_ledger_fact(value="not numeric")], mapping)

    # Then
    assert not selection.specs
    assert selection.unsupported[0].reason == "invalid_value"


def test__given_overflow_value__then_it_is_reported_as_unsupported() -> None:
    # Given
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        },
        filter_by_domain={"all_individual_income_tax_returns": "is_tax_return"},
    )

    # When
    selection = select_ledger_targets([_ledger_fact(value="1e10000")], mapping)

    # Then
    assert not selection.specs
    assert selection.unsupported[0].reason == "invalid_value"


def test__given_negative_value_without_signed_mapping__then_it_is_unsupported() -> None:
    # Given
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        },
        filter_by_domain={"all_individual_income_tax_returns": "is_tax_return"},
    )

    # When
    selection = select_ledger_targets([_ledger_fact(value=-1)], mapping)

    # Then
    assert not selection.specs
    assert selection.unsupported[0].reason == "missing_signed_target_mapping"


def test__given_negative_value_with_signed_mapping__then_target_is_signed() -> None:
    # Given
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        },
        filter_by_domain={"all_individual_income_tax_returns": "is_tax_return"},
        signed_by_concept=frozenset({"us:statutes/26/62#adjusted_gross_income"}),
    )

    # When
    selection = select_ledger_targets([_ledger_fact(value=-1)], mapping)

    # Then
    assert not selection.unsupported
    assert selection.specs[0].signed is True


def test__given_ledger_target_metadata__then_coverage_gate_uses_structured_fields() -> (
    None
):
    # Given
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        },
        filter_by_domain={"all_individual_income_tax_returns": "is_tax_return"},
    )
    selection = select_ledger_targets([_ledger_fact()], mapping)
    requirement = TargetCoverageRequirement(
        requirement_id="soi_agi_total",
        label="SOI AGI total",
        accepted_measures=("adjusted_gross_income",),
        required_metadata=(
            ("ledger_source", "policyengine-ledger-data"),
            ("ledger_measure_concept", "us:statutes/26/62#adjusted_gross_income"),
            ("ledger_geography_level", "country"),
            ("ledger_filter_income_range", "all"),
        ),
    )

    # When
    result = target_profile_coverage_gate(selection.specs, [requirement])

    # Then
    assert result.passed


def test__given_current_soi_like_row__then_ledger_adapter_matches_current_target_shape() -> (
    None
):
    # Given
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        },
        entity_by_ledger_entity={"tax_unit": "tax_unit"},
        family_by_source_name={"irs_soi": "irs_soi"},
        filter_by_domain={"all_individual_income_tax_returns": "is_tax_return"},
    )

    # When
    spec = select_ledger_targets([_ledger_fact()], mapping).specs[0]

    # Then
    assert spec.entity == "tax_unit"
    assert spec.measure == "adjusted_gross_income"
    assert spec.value == 15_286_017_359_000
    assert spec.period == 2023
    assert spec.family == "irs_soi"
    assert spec.signed is False


def test_ledger_metadata_records_assertion_and_fact_period():
    from microcosm.build.ledger_targets import (
        LedgerTargetMapping,
        target_spec_from_ledger_fact,
    )

    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        },
        filter_by_domain={"all_individual_income_tax_returns": "is_tax_filer"},
    )
    # Legacy rows that omit the assertion field are not stamped in metadata
    # (absence means observation-by-default to readers, matching the loader).
    legacy = target_spec_from_ledger_fact(_consumer_fact_row(), mapping)
    assert "ledger_assertion" not in legacy.metadata
    assert legacy.metadata["ledger_fact_period"] == "2023"

    observation = target_spec_from_ledger_fact(
        _consumer_fact_row(assertion="observation"),
        mapping,
    )
    assert observation.metadata["ledger_assertion"] == "observation"

    projection = target_spec_from_ledger_fact(
        _consumer_fact_row(assertion="source_projection"),
        mapping,
    )
    assert projection.metadata["ledger_assertion"] == "source_projection"


def test_ledger_reference_selector_matches_assertion_key():
    reference = LedgerTargetReference(
        name="cbo_projected_agi",
        ledger_selector={
            "source_measure_id": "adjusted_gross_income",
            "assertion": "source_projection",
        },
        entity="household",
        measure="adjusted_gross_income",
        family="cbo",
        assertion_policy="allow_source_projection",
    )

    registry = compile_ledger_target_references(
        [_consumer_fact_row(assertion="source_projection")],
        [reference],
        country="us",
    )

    (spec,) = registry.specs
    assert spec.metadata["ledger_resolved_assertion"] == "source_projection"


def test_ledger_reference_selector_treats_absent_assertion_as_observation():
    reference = LedgerTargetReference(
        name="observed_agi",
        ledger_selector={
            "source_measure_id": "adjusted_gross_income",
            "assertion": "observation",
        },
        entity="household",
        measure="adjusted_gross_income",
        family="irs_soi",
        period=2024,
    )

    registry = compile_ledger_target_references(
        [_consumer_fact_row(value=15_000_000_000_000)],
        [reference],
        country="us",
    )

    (spec,) = registry.specs
    assert spec.value == 15_000_000_000_000
    assert "ledger_assertion" not in spec.metadata
    assert spec.metadata["ledger_resolved_assertion"] == "observation"


def test_ledger_reference_projection_fact_excluded_by_default():
    reference = LedgerTargetReference(
        name="cbo_projected_agi",
        ledger_selector={"source_measure_id": "adjusted_gross_income"},
        entity="household",
        measure="adjusted_gross_income",
        family="cbo",
        period=2024,
    )

    with pytest.raises(ValueError, match="at or before target period"):
        compile_ledger_target_references(
            [
                _consumer_fact_row(
                    aggregate_fact_key="ledger.aggregate_fact.v2:proj123",
                    legacy_fact_key="ledger.fact.v1:proj123",
                    assertion="source_projection",
                    value=16_000_000_000_000,
                )
            ],
            [reference],
            country="us",
        )


@pytest.mark.parametrize(
    "identifier_field",
    ["ledger_fact_key", "ledger_source_record_id"],
)
def test_ledger_reference_identifier_cannot_bypass_observed_only_policy(
    identifier_field,
) -> None:
    fact = _consumer_fact_row(
        aggregate_fact_key="ledger.aggregate_fact.v2:projected-identifier",
        assertion="source_projection",
    )
    identifier = (
        fact["aggregate_fact_key"]
        if identifier_field == "ledger_fact_key"
        else fact["lineage"]["source_record_id"]
    )
    reference = LedgerTargetReference(
        name="identifier-bound observed target",
        **{identifier_field: identifier},
        entity="household",
        measure="adjusted_gross_income",
        family="irs_soi",
        period=2023,
        period_match_policy="exact",
    )

    with pytest.raises(
        ValueError,
        match="assertion_policy='observed_only'.*source_projection",
    ):
        compile_ledger_target_references([fact], [reference], country="us")


@pytest.mark.parametrize(
    "identifier_field", ["ledger_fact_key", "ledger_source_record_id"]
)
@pytest.mark.parametrize("fact_period", [2022, 2023, 2024])
def test_ledger_reference_identifier_enforces_latest_not_after_policy(
    identifier_field, fact_period
) -> None:
    fact = _consumer_fact_row_for_period(fact_period, value=15_000_000_000_000)
    identifier = (
        fact["aggregate_fact_key"]
        if identifier_field == "ledger_fact_key"
        else fact["lineage"]["source_record_id"]
    )
    reference = LedgerTargetReference(
        name="identifier-bound latest target",
        **{identifier_field: identifier},
        entity="household",
        measure="adjusted_gross_income",
        family="irs_soi",
        period=2023,
        period_match_policy="latest_not_after",
    )

    if fact_period > 2023:
        with pytest.raises(ValueError, match="at or before target period"):
            compile_ledger_target_references([fact], [reference], country="us")
    else:
        registry = compile_ledger_target_references([fact], [reference], country="us")
        assert registry.specs[0].value == 15_000_000_000_000


def test_ledger_reference_projection_fact_allowed_by_policy():
    reference = LedgerTargetReference(
        name="cbo_projected_agi",
        ledger_selector={"source_measure_id": "adjusted_gross_income"},
        entity="household",
        measure="adjusted_gross_income",
        family="cbo",
        period=2024,
        assertion_policy="allow_source_projection",
    )

    registry = compile_ledger_target_references(
        [
            _consumer_fact_row(
                aggregate_fact_key="ledger.aggregate_fact.v2:proj123",
                legacy_fact_key="ledger.fact.v1:proj123",
                assertion="source_projection",
                value=16_000_000_000_000,
            )
        ],
        [reference],
        country="us",
    )

    (spec,) = registry.specs
    assert spec.value == 16_000_000_000_000
    assert spec.metadata["ledger_assertion"] == "source_projection"
    assert spec.metadata["ledger_resolved_assertion"] == "source_projection"
    assert spec.metadata["ledger_assertion_policy"] == "allow_source_projection"


def test_ledger_reference_absent_assertion_fact_is_observation_by_default():
    reference = LedgerTargetReference(
        name="observed_agi",
        ledger_selector={"source_measure_id": "adjusted_gross_income"},
        entity="household",
        measure="adjusted_gross_income",
        family="irs_soi",
        period=2024,
    )

    registry = compile_ledger_target_references(
        [_consumer_fact_row(value=15_000_000_000_000)],
        [reference],
        country="us",
    )

    (spec,) = registry.specs
    assert spec.value == 15_000_000_000_000
    assert "ledger_assertion" not in spec.metadata
    assert spec.metadata["ledger_resolved_assertion"] == "observation"
    assert spec.metadata["ledger_assertion_policy"] == "observed_only"


def test_ledger_reference_latest_selection_uses_policy_eligible_facts():
    observed = _consumer_fact_row_for_period(2023, value=15_000_000_000_000)
    projection = _consumer_fact_row_for_period(2024, value=16_000_000_000_000)
    projection["assertion"] = "source_projection"
    reference = LedgerTargetReference(
        name="latest observed agi",
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "adjusted_gross_income",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "tax_unit",
            "layout_groupby_value_id": "all",
        },
        entity="tax_unit",
        measure="adjusted_gross_income",
        period=2024,
        family="irs_soi",
    )

    registry = compile_ledger_target_references(
        [observed, projection], [reference], country="us"
    )

    assert registry.specs[0].value == 15_000_000_000_000


def _target_spec_via_contract_route(fact, reference, resolution_route):
    if resolution_route == "direct_helper":
        return target_spec_from_ledger_reference(fact, reference)
    if resolution_route == "ledger_fact_key":
        reference = replace(reference, ledger_fact_key=fact["aggregate_fact_key"])
    elif resolution_route == "ledger_source_record_id":
        reference = replace(
            reference,
            ledger_source_record_id=fact["lineage"]["source_record_id"],
        )
    else:
        assert resolution_route == "selector"
    (spec,) = compile_ledger_target_references([fact], [reference], country="us").specs
    return spec


@pytest.mark.parametrize(
    "resolution_route",
    ["selector", "ledger_fact_key", "ledger_source_record_id", "direct_helper"],
)
@pytest.mark.parametrize(
    ("period_type", "invalid_period"),
    [
        ("academic_year", "2023_25"),
        ("academic_year", "2023_2025"),
        ("academic_year", "2023_04"),
        ("tax_year", "2023_25"),
        ("calendar_year", "2023_2025"),
        ("fiscal_year", "2023_00"),
        ("month", "2023_00"),
        ("month", "2023_13"),
        ("month", "2023_24"),
        ("month", "2023_2024"),
        ("month", "2023"),
    ],
)
def test_exact_period_contract_refuses_equal_malformed_untyped_labels(
    resolution_route, period_type, invalid_period
) -> None:
    fact = _consumer_fact_row(period={"type": period_type, "value": invalid_period})
    reference = _exact_agi_reference(
        ledger_selector={"period_type": period_type},
        period=invalid_period,
    )

    with pytest.raises(ValueError, match="exact (target )?period"):
        _target_spec_via_contract_route(fact, reference, resolution_route)


@pytest.mark.parametrize(
    "resolution_route",
    ["selector", "ledger_fact_key", "ledger_source_record_id", "direct_helper"],
)
@pytest.mark.parametrize(
    ("period_type", "reference_period", "fact_period"),
    [
        ("tax_year", 2023, "ty2023"),
        ("calendar_year", "2023", "calendar_year_2023"),
        ("fiscal_year", "2023_24", "fy2023_2024"),
        ("academic_year", "2003_04", "ay2003_04"),
        ("academic_year", "1999_00", "academic_year_1999_2000"),
        ("academic_year", 2023, "ay2023"),
        ("month", "2003_04", "month_2003_04"),
        ("month", "2023_1", "month_2023_01"),
        ("academic_year", "publisher_revision_a", "publisher_revision_a"),
        ("reporting_window", "publisher_release_a", "publisher_release_a"),
    ],
)
def test_exact_period_contract_preserves_valid_aliases_and_opaque_labels(
    resolution_route, period_type, reference_period, fact_period
) -> None:
    fact = _consumer_fact_row(period={"type": period_type, "value": fact_period})
    reference = _exact_agi_reference(
        ledger_selector={"period_type": period_type},
        period=reference_period,
    )

    spec = _target_spec_via_contract_route(fact, reference, resolution_route)

    assert spec.value == fact["value"]
    assert spec.period == reference_period


@pytest.mark.parametrize(
    "resolution_route",
    ["selector", "ledger_fact_key", "ledger_source_record_id", "direct_helper"],
)
@pytest.mark.parametrize("period_match_policy", ["exact", "latest_not_after"])
@pytest.mark.parametrize("vintage_pin", ["2010_census", ["2010_census", "2000_census"]])
@pytest.mark.parametrize("fact_vintage", ["2010_census", "2020_census", None, ""])
def test_geography_vintage_contract_applies_to_every_resolution_route(
    resolution_route, period_match_policy, vintage_pin, fact_vintage
) -> None:
    fact = _consumer_fact_row()
    if fact_vintage is None:
        fact["geography"].pop("vintage")
    else:
        fact["geography"]["vintage"] = fact_vintage
    reference = _exact_agi_reference(
        ledger_selector={"geography_vintage": vintage_pin},
        period_match_policy=period_match_policy,
    )

    if fact_vintage != "2010_census":
        with pytest.raises(ValueError, match="(vintage|fact selector)"):
            _target_spec_via_contract_route(fact, reference, resolution_route)
    else:
        spec = _target_spec_via_contract_route(fact, reference, resolution_route)
        assert spec.metadata["ledger_geography_vintage"] == "2010_census"
        assert spec.value == fact["value"]


@pytest.mark.parametrize(
    "resolution_route",
    ["selector", "ledger_fact_key", "ledger_source_record_id", "direct_helper"],
)
def test_geography_vintage_contract_does_not_add_an_undeclared_pin(
    resolution_route,
) -> None:
    fact = _consumer_fact_row()
    fact["geography"].pop("vintage")

    spec = _target_spec_via_contract_route(
        fact, _exact_agi_reference(), resolution_route
    )

    assert spec.value == fact["value"]


@pytest.mark.parametrize(
    "invalid_period", ["2023_25", "2023_2025", "2023_00", "2023_13"]
)
def test_period_contract_comparator_rejects_malformed_numeric_literal_equality(
    invalid_period,
) -> None:
    assert not period_values_semantically_equal(invalid_period, invalid_period)


def test_exact_period_contract_sum_keeps_equivalent_untyped_annual_range_cells() -> (
    None
):
    first = _consumer_fact_row_for_period(2003, value=10.0)
    first["period"] = {"type": "academic_year", "value": "2003_04"}
    second = _consumer_fact_row_for_period(2003, value=20.0)
    second["aggregate_fact_key"] += "-second"
    second["legacy_fact_key"] += "-second"
    second["semantic_fact_key"] += "-second"
    second["lineage"]["source_record_id"] += ".second"
    second["period"] = {"type": "academic_year", "value": "ay2003_04"}
    reference = _exact_agi_reference(
        ledger_selector={"period_type": "academic_year"},
        period="academic_year_2003_2004",
        value_operation="sum",
    )

    (spec,) = compile_ledger_target_references(
        [first, second], [reference], country="us"
    ).specs

    assert spec.value == 30.0  # Both synthetic cells belong to the same academic year.


def test__given_mixed_epoch_fact_feed__then_both_eras_compile_to_targets() -> None:
    """Ledger-era and chronicle-era rows calibrate side by side.

    During Chronicle's rename cutover a feed carries history under
    ``ledger.*`` domains beside newly emitted rows under ``chronicle.*``
    (PolicyEngine/chronicle#143). Keys are opaque to this compiler, so both
    must select — and each target's name and metadata must carry its own
    row's key verbatim rather than being normalised onto one epoch.
    """
    # Given
    ledger_era = _consumer_fact_row()
    chronicle_era = _consumer_fact_row(
        aggregate_fact_key="chronicle.aggregate_fact.v3:def456",
        semantic_fact_key="chronicle.semantic_fact.v3:def456",
        lineage={
            "source_record_id": "irs_soi.ty2024.table_1_1.all.adjusted_gross_income",
            "source_cell_keys": ["chronicle.source_cell.v2:cell"],
            "source_row_keys": [],
        },
    )
    chronicle_era.pop("legacy_fact_key", None)
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        },
        entity_by_ledger_entity={"tax_unit": "tax_unit"},
        filter_by_domain={"all_individual_income_tax_returns": "is_tax_return"},
    )

    # When
    selection = select_ledger_targets([ledger_era, chronicle_era], mapping)

    # Then
    assert not selection.unsupported
    assert [spec.name for spec in selection.specs] == [
        "ledger.aggregate_fact.v2:abc123",
        "chronicle.aggregate_fact.v3:def456",
    ]
    chronicle_spec = selection.specs[1]
    assert (
        chronicle_spec.metadata["ledger_fact_key"]
        == "chronicle.aggregate_fact.v3:def456"
    )
    # The diagnostic field names stay ledger-era: they are frozen at v1
    # (microcosm#639) and name a slot, not an epoch.
    assert (
        chronicle_spec.metadata["ledger_aggregate_fact_key"]
        == "chronicle.aggregate_fact.v3:def456"
    )
    assert (
        chronicle_spec.metadata["ledger_semantic_fact_key"]
        == "chronicle.semantic_fact.v3:def456"
    )


def test__given_chronicle_era_reference_pin__then_it_resolves_against_the_feed() -> (
    None
):
    """A reference pinned to a chronicle-era key resolves without a code change."""
    # Given
    reference = LedgerTargetReference(
        name="nation/irs/adjusted gross income/total",
        ledger_fact_key="chronicle.aggregate_fact.v3:def456",
        entity="tax_unit",
        measure="adjusted_gross_income",
        filter="is_tax_return",
        period=2024,
        source="IRS SOI Table 1.1",
        family="irs_soi",
    )
    fact = _consumer_fact_row(
        aggregate_fact_key="chronicle.aggregate_fact.v3:def456",
        semantic_fact_key="chronicle.semantic_fact.v3:def456",
    )
    fact.pop("legacy_fact_key", None)

    # When
    registry = compile_ledger_target_references([fact], [reference], country="us")

    # Then
    assert [spec.name for spec in registry.specs] == [
        "nation/irs/adjusted gross income/total"
    ]
    assert (
        registry.specs[0].metadata["ledger_fact_key"]
        == "chronicle.aggregate_fact.v3:def456"
    )


# Equal missing identities must not count as a known common publication.
@pytest.mark.parametrize("summed", [False, True])
@pytest.mark.parametrize("field", ["source_release_key", "source_sha256"])
@pytest.mark.parametrize("bad_value", [None, "", " ", 1])
def test_monthly_window_requires_actual_publication_identity(summed, field, bad_value):
    rows = (
        _window_cell_rows()
        if summed
        else [_window_fact_row(month, value=1) for month in _FISCAL_MONTHS]
    )
    reference = _sum_window_reference() if summed else _window_reference()
    for row in rows:
        owner = row if field == "source_release_key" else row["source"]
        if bad_value is None:
            owner.pop(field)
        else:
            owner[field] = bad_value
    with pytest.raises(ValueError, match="requires nonempty source_release_key"):
        compile_ledger_target_references(rows, [reference], country="us")
    # The same authority must run if a caller bypasses selector resolution.
    with pytest.raises(ValueError, match="requires nonempty source_release_key"):
        target_spec_from_ledger_reference(tuple(rows), reference)


def test_single_fact_hierarchy_inherits_groupby_first_and_exact_dimensions() -> None:
    groupby_id = "us:statutes/26/62#adjusted_gross_income"
    fact = _consumer_fact_row(
        dimensions={groupby_id: "all", "filing_status": "single"},
        dimension_labels={
            groupby_id: "Adjusted gross income band",
            "filing_status": "Filing status",
        },
        dimension_value_labels={
            "filing_status": {"single": "Single return"},
        },
    )

    (spec,) = compile_ledger_target_references(
        [fact], [_exact_agi_reference()], country="us"
    ).specs

    assert spec.hierarchy is not None
    assert [dimension.id for dimension in spec.hierarchy.dimensions] == [
        groupby_id,
        "filing_status",
    ]
    assert spec.hierarchy.dimensions[0].label == "Adjusted gross income band"
    assert spec.hierarchy.dimensions[0].value_label == (
        "All adjusted gross income returns"
    )
    assert spec.hierarchy.dimensions[1].value_label == "Single return"
    assert spec.hierarchy.target.label == "United States adjusted gross income"


def _ordinal_fact(ordinal: object, *, key: str = "first", **overrides) -> dict:
    """An AGI fact whose group-by row sits at ``ordinal`` in its table."""

    fact = _consumer_fact_row(
        aggregate_fact_key=f"ledger.aggregate_fact.v2:{key}",
        legacy_fact_key=f"ledger.fact.v1:{key}",
        semantic_fact_key=f"ledger.semantic_fact.v2:{key}",
        lineage={
            "source_record_id": f"irs_soi.ty2023.table_1_1.{key}.adjusted_gross_income",
            "source_cell_keys": [f"ledger.source_cell.v1:{key}"],
            "source_row_keys": [],
        },
        dimensions={"filing_status": "single"},
        dimension_labels={
            "us:statutes/26/62#adjusted_gross_income": "Adjusted gross income band",
            "filing_status": "Filing status",
        },
        dimension_value_labels={"filing_status": {"single": "Single return"}},
        **overrides,
    )
    if ordinal is not None:
        fact["layout"] = {**fact["layout"], "groupby_ordinal": ordinal}
    return fact


def test_groupby_value_takes_its_source_row_position_as_value_rank() -> None:
    (spec,) = compile_ledger_target_references(
        [_ordinal_fact(3)], [_exact_agi_reference()], country="us"
    ).specs

    groupby, filing_status = spec.hierarchy.dimensions
    assert groupby.value_rank == 3
    assert groupby.to_dict()["value_rank"] == 3
    # Chronicle gives a non-group-by dimension's values no position.
    assert filing_status.value_rank is None


@pytest.mark.parametrize(
    ("ordinals", "rank"),
    [((4, 4), 4), ((4, 5), None), ((4, None), None), ((None, None), None)],
)
def test_multi_fact_value_rank_needs_one_position_on_every_fact(
    ordinals: tuple[object, object], rank: int | None
) -> None:
    facts = [
        _ordinal_fact(ordinal, key=key, value=value)
        for ordinal, key, value in zip(
            ordinals, ("first", "second"), (10.0, 20.0), strict=True
        )
    ]

    (spec,) = compile_ledger_target_references(
        facts, [_exact_agi_reference(value_operation="sum")], country="us"
    ).specs

    assert spec.hierarchy.dimensions[0].value_rank == rank


@pytest.mark.parametrize("ordinal", [-1, True, 2.0, "2"])
def test_a_malformed_groupby_ordinal_gives_no_value_rank(ordinal: object) -> None:
    (spec,) = compile_ledger_target_references(
        [_ordinal_fact(ordinal)], [_exact_agi_reference()], country="us"
    ).specs

    assert spec.hierarchy.dimensions[0].value_rank is None


def test_a_derived_fact_gives_no_value_rank() -> None:
    # A Microcosm-derived fact copies its source row's layout but describes
    # another value (a translated district), so its ordinal ranks nothing.
    derived = _ordinal_fact(3)
    derived["aggregate_fact_key"] = "microcosm.derived_fact.example.v1:first"

    (spec,) = compile_ledger_target_references(
        [derived], [_exact_agi_reference()], country="us"
    ).specs

    assert spec.hierarchy.dimensions[0].value_rank is None


def test_a_derived_fact_keeps_its_own_value_not_its_source_rows() -> None:
    derived = _hierarchy_member_fact(
        "derived",
        value=10.0,
        dimensions={"district": "current_0102"},
        dimension_labels={"district": "Congressional district"},
        dimension_value_labels={"district": {"current_0102": "Alabama 2"}},
        layout={
            "record_set_id": "irs_soi.ty2023.table_1_1",
            "groupby_dimension": "district",
            "groupby_dimension_label": "Congressional district",
            "groupby_ordinal": 1,
            "groupby_value_id": "former_0101",
            "groupby_value_label": "Alabama 1",
            "measure_id": "adjusted_gross_income",
        },
    )
    source_keyed = {**derived}
    derived["aggregate_fact_key"] = "microcosm.derived_fact.example.v1:first"

    (spec,) = compile_ledger_target_references(
        [derived], [_sum_hierarchy_reference()], country="us"
    ).specs

    assert spec.hierarchy is not None
    assert spec.hierarchy.dimensions == (
        HierarchyDimension(
            id="district",
            label="Congressional district",
            value_id="current_0102",
            value_label="Alabama 2",
        ),
    )
    with pytest.raises(LedgerHierarchyMetadataError, match="conflicting values"):
        compile_ledger_target_references(
            [source_keyed], [_sum_hierarchy_reference()], country="us"
        )


def test_multi_fact_hierarchy_keeps_only_constant_dimensions() -> None:
    first = _consumer_fact_row(
        value=10.0,
        dimensions={"band": "low", "sex": "all"},
        dimension_labels={
            "band": "Income band",
            "sex": "Sex",
            "us:statutes/26/62#adjusted_gross_income": ("Adjusted gross income band"),
        },
        dimension_value_labels={
            "band": {"low": "Low income"},
            "sex": {"all": "All people"},
        },
    )
    second = _consumer_fact_row(
        aggregate_fact_key="ledger.aggregate_fact.v2:second",
        legacy_fact_key="ledger.fact.v1:second",
        semantic_fact_key="ledger.semantic_fact.v2:second",
        lineage={
            "source_record_id": (
                "irs_soi.ty2023.table_1_1.second.adjusted_gross_income"
            ),
            "source_cell_keys": ["ledger.source_cell.v1:second"],
            "source_row_keys": [],
        },
        value=20.0,
        dimensions={"band": "high", "sex": "all"},
        dimension_labels={
            "band": "Income band",
            "sex": "Sex",
            "us:statutes/26/62#adjusted_gross_income": ("Adjusted gross income band"),
        },
        dimension_value_labels={
            "band": {"high": "High income"},
            "sex": {"all": "All people"},
        },
    )
    reference = _exact_agi_reference(value_operation="sum")

    (spec,) = compile_ledger_target_references(
        [first, second], [reference], country="us"
    ).specs

    assert spec.value == 30.0
    assert spec.hierarchy is not None
    assert [dimension.id for dimension in spec.hierarchy.dimensions] == [
        "us:statutes/26/62#adjusted_gross_income",
        "sex",
    ]
    assert spec.metadata["ledger_aggregation_varying_dimensions"] == '["band"]'


def _sum_hierarchy_reference(**overrides) -> LedgerTargetReference:
    selector = {
        "source_name": "irs_soi",
        "source_measure_id": "adjusted_gross_income",
        "period_type": "tax_year",
        "geography_level": "country",
        "geography_id": "0100000US",
        "entity_name": "tax_unit",
    }
    return _exact_agi_reference(
        ledger_selector=selector,
        value_operation="sum",
        **overrides,
    )


def _hierarchy_member_fact(key: str, *, value: float, **overrides) -> dict:
    return _consumer_fact_row(
        aggregate_fact_key=f"ledger.aggregate_fact.v2:{key}",
        legacy_fact_key=f"ledger.fact.v1:{key}",
        semantic_fact_key=f"ledger.semantic_fact.v2:{key}",
        lineage={
            "source_record_id": f"irs_soi.ty2023.table_1_1.{key}.adjusted_gross_income",
            "source_cell_keys": [f"ledger.source_cell.v1:{key}"],
            "source_row_keys": [],
        },
        value=value,
        **overrides,
    )


@pytest.mark.parametrize("reverse_order", [False, True])
def test_multi_fact_hierarchy_inherits_dimension_split_across_dimensions_and_layout(
    reverse_order: bool,
) -> None:
    """Issue #1515: matching value split across ``dimensions`` and ``layout``."""
    explicit = _hierarchy_member_fact(
        "a-explicit",
        value=10.0,
        dimensions={"loan_type": "a", "sex": "female"},
        dimension_labels={"loan_type": "Loan type", "sex": "Sex"},
        dimension_value_labels={
            "loan_type": {"a": "Type A"},
            "sex": {"female": "Female"},
        },
        layout={"record_set_id": "irs_soi.ty2023.table_1_1"},
    )
    layout_fact = _hierarchy_member_fact(
        "b-layout",
        value=20.0,
        dimensions={"sex": "male"},
        dimension_labels={"sex": "Sex"},
        dimension_value_labels={"sex": {"male": "Male"}},
        layout={
            "record_set_id": "irs_soi.ty2023.table_1_1",
            "groupby_dimension": "loan_type",
            "groupby_value_id": "a",
            "groupby_dimension_label": "Loan type",
            "groupby_value_label": "Type A",
            "groupby_ordinal": 2,
            "measure_id": "adjusted_gross_income",
        },
    )
    facts = [layout_fact, explicit] if reverse_order else [explicit, layout_fact]

    (spec,) = compile_ledger_target_references(
        facts, [_sum_hierarchy_reference()], country="us"
    ).specs

    assert spec.value == 30.0
    assert spec.hierarchy is not None
    assert spec.hierarchy.dimensions == (
        HierarchyDimension(
            id="loan_type",
            label="Loan type",
            value_id="a",
            value_label="Type A",
            value_rank=None,
        ),
    )
    assert spec.metadata["ledger_aggregation_varying_dimensions"] == '["sex"]'


def test_multi_fact_hierarchy_marks_differing_mixed_and_layout_dimensions_as_varying() -> (
    None
):
    explicit = _hierarchy_member_fact(
        "mixed-diff-a",
        value=10.0,
        dimensions={"loan_type": "a", "sex": "all"},
        dimension_labels={"loan_type": "Loan type", "sex": "Sex"},
        dimension_value_labels={
            "loan_type": {"a": "Type A"},
            "sex": {"all": "All people"},
        },
        layout={"record_set_id": "irs_soi.ty2023.table_1_1"},
    )
    layout_other = _hierarchy_member_fact(
        "mixed-diff-b",
        value=20.0,
        dimensions={"sex": "all"},
        dimension_labels={"sex": "Sex"},
        dimension_value_labels={"sex": {"all": "All people"}},
        layout={
            "record_set_id": "irs_soi.ty2023.table_1_1",
            "groupby_dimension": "loan_type",
            "groupby_value_id": "b",
            "groupby_dimension_label": "Loan type",
            "groupby_value_label": "Type B",
            "measure_id": "adjusted_gross_income",
        },
    )

    (mixed_spec,) = compile_ledger_target_references(
        [explicit, layout_other], [_sum_hierarchy_reference()], country="us"
    ).specs
    assert mixed_spec.hierarchy is not None
    assert mixed_spec.hierarchy.dimensions == (
        HierarchyDimension(
            id="sex", label="Sex", value_id="all", value_label="All people"
        ),
    )
    assert (
        mixed_spec.metadata["ledger_aggregation_varying_dimensions"] == '["loan_type"]'
    )

    layout_a = _hierarchy_member_fact(
        "layout-diff-a",
        value=10.0,
        dimensions={"sex": "all"},
        dimension_labels={"sex": "Sex"},
        dimension_value_labels={"sex": {"all": "All people"}},
        layout={
            "record_set_id": "irs_soi.ty2023.table_1_1",
            "groupby_dimension": "loan_type",
            "groupby_value_id": "a",
            "groupby_dimension_label": "Loan type",
            "groupby_value_label": "Type A",
            "measure_id": "adjusted_gross_income",
        },
    )
    (both_layout_spec,) = compile_ledger_target_references(
        [layout_a, layout_other], [_sum_hierarchy_reference()], country="us"
    ).specs
    assert both_layout_spec.hierarchy is not None
    assert both_layout_spec.hierarchy.dimensions == (
        HierarchyDimension(
            id="sex", label="Sex", value_id="all", value_label="All people"
        ),
    )
    assert (
        both_layout_spec.metadata["ledger_aggregation_varying_dimensions"]
        == '["loan_type"]'
    )


def test_multi_fact_hierarchy_marks_layout_only_subset_dimension_as_varying() -> None:
    with_layout = _hierarchy_member_fact(
        "subset-layout",
        value=10.0,
        dimensions={"sex": "all"},
        dimension_labels={"sex": "Sex"},
        dimension_value_labels={"sex": {"all": "All people"}},
        layout={
            "record_set_id": "irs_soi.ty2023.table_1_1",
            "groupby_dimension": "loan_type",
            "groupby_value_id": "a",
            "groupby_dimension_label": "Loan type",
            "groupby_value_label": "Type A",
            "measure_id": "adjusted_gross_income",
        },
    )
    without_layout = _hierarchy_member_fact(
        "subset-plain",
        value=20.0,
        dimensions={"sex": "all"},
        dimension_labels={"sex": "Sex"},
        dimension_value_labels={"sex": {"all": "All people"}},
        layout={"record_set_id": "irs_soi.ty2023.table_1_1"},
    )

    (spec,) = compile_ledger_target_references(
        [with_layout, without_layout], [_sum_hierarchy_reference()], country="us"
    ).specs

    assert spec.hierarchy is not None
    assert spec.hierarchy.dimensions == (
        HierarchyDimension(
            id="sex", label="Sex", value_id="all", value_label="All people"
        ),
    )
    assert spec.metadata["ledger_aggregation_varying_dimensions"] == '["loan_type"]'


def test_hierarchy_rejects_same_fact_conflicting_dimension_and_layout_groupby_value() -> (
    None
):
    conflicting = _hierarchy_member_fact(
        "conflict",
        value=10.0,
        dimensions={"loan_type": "a"},
        dimension_labels={"loan_type": "Loan type"},
        dimension_value_labels={"loan_type": {"a": "Type A", "b": "Type B"}},
        layout={
            "record_set_id": "irs_soi.ty2023.table_1_1",
            "groupby_dimension": "loan_type",
            "groupby_value_id": "b",
            "groupby_dimension_label": "Loan type",
            "groupby_value_label": "Type B",
            "measure_id": "adjusted_gross_income",
        },
    )
    single_ref = _exact_agi_reference(
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "adjusted_gross_income",
            "period_type": "tax_year",
            "geography_level": "country",
            "geography_id": "0100000US",
            "entity_name": "tax_unit",
        }
    )

    with pytest.raises(LedgerHierarchyMetadataError, match="conflicting values"):
        compile_ledger_target_references([conflicting], [single_ref], country="us")

    plain = _hierarchy_member_fact(
        "plain",
        value=20.0,
        dimensions={"loan_type": "a"},
        dimension_labels={"loan_type": "Loan type"},
        dimension_value_labels={"loan_type": {"a": "Type A"}},
        layout={"record_set_id": "irs_soi.ty2023.table_1_1"},
    )
    with pytest.raises(LedgerHierarchyMetadataError, match="conflicting values"):
        compile_ledger_target_references(
            [conflicting, plain],
            [_sum_hierarchy_reference(hierarchy=None)],
            country="us",
        )


def _loan_type_fact(
    key: str, *, own: str, row: str, value_labels: dict[str, str], **overrides
) -> dict:
    return _hierarchy_member_fact(
        key,
        value=10.0,
        dimensions={"loan_type": own, **overrides.pop("dimensions", {})},
        dimension_labels=overrides.pop(
            "dimension_labels", {"loan_type": "Loan type", "sex": "Sex"}
        ),
        dimension_value_labels={
            "loan_type": value_labels,
            **overrides.pop("dimension_value_labels", {}),
        },
        layout={
            "record_set_id": "irs_soi.ty2023.table_1_1",
            "groupby_dimension": "loan_type",
            "groupby_value_id": row,
            "groupby_dimension_label": "Loan type",
            "groupby_value_label": overrides.pop("row_label", f"Type {row}"),
            "measure_id": "adjusted_gross_income",
        },
        **overrides,
    )


@pytest.mark.parametrize(
    "conflicting",
    [
        # Nothing ties the row to the value, whether or not the fact lists it.
        _loan_type_fact("sparse", own="a", row="b", value_labels={"a": "Type A"}),
        # The row ends in the value, but not after the fact's own area.
        _loan_type_fact(
            "other-area", own="aged", row="ohio_aged", value_labels={"aged": "Aged"}
        ),
        _loan_type_fact(
            "negated", own="direct", row="not_direct", value_labels={"direct": "Direct"}
        ),
        # Another dimension has the row's id, under another label.
        _loan_type_fact(
            "other-dimension",
            own="a",
            row="all",
            row_label="All loans",
            value_labels={"a": "Type A"},
            dimensions={"sex": "all"},
            dimension_value_labels={"sex": {"all": "All people"}},
        ),
        # The same id and label in another dimension, which nothing pairs with
        # this one.
        _loan_type_fact(
            "unpaired-dimension",
            own="a",
            row="all",
            row_label="All",
            value_labels={"a": "Type A"},
            dimensions={"sex": "all"},
            dimension_value_labels={"sex": {"all": "All"}},
        ),
        # Case alone tells two listed values apart.
        _loan_type_fact(
            "case", own="M", row="m", value_labels={"M": "Mortgage", "m": "Medical"}
        ),
        # The two spellings have different labels, though only one is listed.
        _loan_type_fact(
            "case-labels",
            own="M",
            row="m",
            row_label="Medical",
            value_labels={"M": "Mortgage"},
        ),
        # The row is listed as a value of its own, without a label.
        _loan_type_fact(
            "listed-without-label",
            own="M",
            row="m",
            row_label="Mortgage",
            value_labels={"M": "Mortgage", "m": None},
        ),
        # "All areas" is the whole country only.
        _loan_type_fact(
            "all-areas",
            own="aged",
            row="all_areas_aged",
            value_labels={"aged": "Aged"},
            geography={"level": "state", "id": "0400000US39", "name": "Ohio"},
        ),
        _loan_type_fact(
            "area-named-all-areas",
            own="aged",
            row="all_areas_aged",
            value_labels={"aged": "Aged"},
            geography={"level": "state", "id": "0400000US39", "name": "All Areas"},
        ),
    ],
    ids=lambda fact: fact["legacy_fact_key"].rsplit(":")[-1],
)
def test_a_row_name_the_fact_does_not_explain_is_refused(conflicting: dict) -> None:
    reference = _sum_hierarchy_reference()
    selector = {
        **reference.ledger_selector,
        "geography_level": conflicting["geography"]["level"],
        "geography_id": conflicting["geography"]["id"],
    }
    with pytest.raises(LedgerHierarchyMetadataError, match="conflicting values"):
        compile_ledger_target_references(
            [conflicting], [replace(reference, ledger_selector=selector)], country="us"
        )


def test_an_unpaired_dimension_cannot_name_the_rows_of_an_aggregate() -> None:
    """Both rows are "all", but the facts measure different loan types."""
    facts = [
        _loan_type_fact(
            own,
            own=own,
            row="all",
            row_label="All",
            value_labels={own: own.title()},
            dimensions={"sex": "all"},
            dimension_value_labels={"sex": {"all": "All"}},
        )
        for own in ("direct", "private")
    ]

    with pytest.raises(LedgerHierarchyMetadataError, match="conflicting values"):
        compile_ledger_target_references(
            facts, [_sum_hierarchy_reference(hierarchy=None)], country="us"
        )


#: Three facts as Chronicle writes them, where the row's name in the source
#: table differs from what the fact measures: dimensions, their labels and
#: their value labels, then the layout.
_ROW_NAMED_FACTS = {
    "ssi_area_and_category": (
        {"ssi_category": "aged"},
        {"ssi_category": "SSI eligibility category"},
        {"ssi_category": {"aged": "Aged"}},
        {
            "groupby_dimension": "ssi_category",
            "groupby_dimension_label": "SSI eligibility category",
            "groupby_ordinal": 0,
            "groupby_value_id": "all_areas_aged",
            "groupby_value_label": "All areas aged SSI",
        },
    ),
    "bea_series_code_case": (
        {"bea_nipa.series_code": "A038RC"},
        {"bea_nipa.series_code": "BEA NIPA series code"},
        {"bea_nipa.series_code": {"A038RC": "A038RC"}},
        {
            "groupby_dimension": "bea_nipa.series_code",
            "groupby_dimension_label": "BEA NIPA series code",
            "groupby_ordinal": 0,
            "groupby_value_id": "a038rc",
            "groupby_value_label": "A038RC",
        },
    ),
    "liheap_state_programs": (
        {"administering_entity": "state_programs", "program": "liheap"},
        {"administering_entity": "State programs", "program": "LIHEAP"},
        {
            "administering_entity": {"state_programs": "State programs"},
            "program": {"liheap": "LIHEAP"},
        },
        {
            "groupby_dimension": "program",
            "groupby_dimension_label": "LIHEAP",
            "groupby_ordinal": 0,
            "groupby_value_id": "state_programs",
            "groupby_value_label": "State programs",
        },
    ),
}


def _row_named_fact(shape: str, *, key: str, value: float, **layout) -> dict:
    dimensions, labels, value_labels, groupby = _ROW_NAMED_FACTS[shape]
    return _hierarchy_member_fact(
        key,
        value=value,
        dimensions=dimensions,
        dimension_labels=labels,
        dimension_value_labels=value_labels,
        layout={
            "record_set_id": "irs_soi.ty2023.table_1_1",
            "measure_id": "adjusted_gross_income",
            **groupby,
            **layout,
        },
    )


@pytest.mark.parametrize("shape", sorted(_ROW_NAMED_FACTS))
def test_hierarchy_takes_the_source_rows_name_for_the_groupby_value(shape: str) -> None:
    """The pinned US feed has 346 such facts, and microcosm#2206 refused them."""
    dimensions, labels, value_labels, layout = _ROW_NAMED_FACTS[shape]

    (spec,) = compile_ledger_target_references(
        [_row_named_fact(shape, key=shape, value=10.0)],
        [_sum_hierarchy_reference()],
        country="us",
    ).specs

    assert spec.hierarchy is not None
    groupby_id = layout["groupby_dimension"]
    assert spec.hierarchy.dimensions == (
        HierarchyDimension(
            id=groupby_id,
            label=layout["groupby_dimension_label"],
            value_id=layout["groupby_value_id"],
            value_label=layout["groupby_value_label"],
            value_rank=layout["groupby_ordinal"],
        ),
        *(
            HierarchyDimension(
                id=other,
                label=labels[other],
                value_id=dimensions[other],
                value_label=value_labels[other][dimensions[other]],
            )
            for other in sorted(set(dimensions) - {groupby_id})
        ),
    )


@pytest.mark.parametrize("change", ["row label", "entity label", "entity"])
def test_a_program_row_takes_only_its_administering_entitys_name(change: str) -> None:
    fact = _row_named_fact("liheap_state_programs", key="liheap", value=10.0)
    if change == "row label":
        fact["layout"] = {**fact["layout"], "groupby_value_label": "Tribal programs"}
    elif change == "entity label":
        fact["dimension_value_labels"] = {
            **fact["dimension_value_labels"],
            "administering_entity": {"state_programs": "Tribal programs"},
        }
    else:
        fact["dimensions"] = {
            **fact["dimensions"],
            "administering_entity": "tribal_programs",
        }

    with pytest.raises(LedgerHierarchyMetadataError, match="conflicting values"):
        compile_ledger_target_references(
            [fact], [_sum_hierarchy_reference()], country="us"
        )


def _state_ssi_fact(state: str, category: str, *, ordinal: int, key: str = "") -> dict:
    """One state row of the SSI table, with the feed's own ids and ordinals."""
    fips = {"Hawaii": "15", "Ohio": "39"}[state]
    fact = _row_named_fact(
        "ssi_area_and_category",
        key=f"{state}-{category}{key}",
        value=10.0,
        groupby_ordinal=ordinal,
        groupby_value_id=f"{state.lower()}_{category}",
        groupby_value_label=f"{state} {category} SSI",
    )
    fact["geography"] = {"level": "state", "id": f"0400000US{fips}", "name": state}
    fact["dimensions"] = {"ssi_category": category}
    fact["dimension_value_labels"] = {"ssi_category": {category: category.title()}}
    return fact


def _state_reference(geography_id: str | None, **overrides) -> LedgerTargetReference:
    reference = _sum_hierarchy_reference(**overrides)
    selector = {**reference.ledger_selector, "geography_level": "state"}
    if geography_id is None:
        del selector["geography_id"]
    else:
        selector["geography_id"] = geography_id
    return replace(reference, ledger_selector=selector)


def test_state_rows_vary_only_when_they_measure_different_values() -> None:
    aged = [
        _state_ssi_fact("Hawaii", "aged", ordinal=49),
        _state_ssi_fact("Ohio", "aged", ordinal=145),
    ]
    blind = _state_ssi_fact("Hawaii", "blind", ordinal=50)
    key = "ledger_aggregation_varying_dimensions"

    def metadata(facts: list[dict]) -> dict:
        (spec,) = compile_ledger_target_references(
            facts, [_state_reference(None, hierarchy=None)], country="us"
        ).specs
        return dict(spec.metadata)

    assert key not in metadata(aged)
    assert key not in metadata(aged[::-1])
    assert metadata([*aged, blind])[key] == '["ssi_category"]'


@pytest.mark.parametrize("reverse", [False, True])
def test_facts_from_two_rows_share_what_both_measure(reverse: bool) -> None:
    facts = [
        _row_named_fact("ssi_area_and_category", key="all-areas", value=10.0),
        _row_named_fact(
            "ssi_area_and_category",
            key="united-states",
            value=20.0,
            groupby_ordinal=7,
            groupby_value_id="united_states_aged",
            groupby_value_label="United States aged SSI",
        ),
    ]

    (spec,) = compile_ledger_target_references(
        facts[::-1] if reverse else facts, [_sum_hierarchy_reference()], country="us"
    ).specs

    assert spec.hierarchy is not None
    assert spec.hierarchy.dimensions == (
        HierarchyDimension(
            id="ssi_category",
            label="SSI eligibility category",
            value_id="aged",
            value_label="Aged",
        ),
    )
    assert "ledger_aggregation_varying_dimensions" not in spec.metadata


def test_facts_from_one_row_share_its_name_and_position() -> None:
    facts = [
        _state_ssi_fact("Hawaii", "aged", ordinal=49),
        _state_ssi_fact("Hawaii", "aged", ordinal=49, key="-again"),
    ]

    (spec,) = compile_ledger_target_references(
        facts, [_state_reference("0400000US15")], country="us"
    ).specs

    assert spec.hierarchy is not None
    assert spec.hierarchy.dimensions == (
        HierarchyDimension(
            id="ssi_category",
            label="SSI eligibility category",
            value_id="hawaii_aged",
            value_label="Hawaii aged SSI",
            value_rank=49,
        ),
    )
    assert "ledger_aggregation_varying_dimensions" not in spec.metadata


@pytest.mark.parametrize("named_in", ["dimensions", "layout"])
@pytest.mark.parametrize("reverse", [False, True])
def test_a_row_named_fact_matches_a_fact_with_one_name(
    named_in: str, reverse: bool
) -> None:
    both = _row_named_fact("ssi_area_and_category", key="both", value=10.0)
    one = _row_named_fact("ssi_area_and_category", key="one", value=20.0)
    if named_in == "dimensions":
        one["layout"] = {"record_set_id": "irs_soi.ty2023.table_1_1"}
    else:
        one["dimensions"] = {}
        one["dimension_value_labels"] = {}
        one["layout"] = {
            **one["layout"],
            "groupby_value_id": "aged",
            "groupby_value_label": "Aged",
        }

    (spec,) = compile_ledger_target_references(
        [one, both] if reverse else [both, one],
        [_sum_hierarchy_reference()],
        country="us",
    ).specs

    assert spec.hierarchy is not None
    assert spec.hierarchy.dimensions == (
        HierarchyDimension(
            id="ssi_category",
            label="SSI eligibility category",
            value_id="aged",
            value_label="Aged",
        ),
    )
    assert "ledger_aggregation_varying_dimensions" not in spec.metadata


def test_two_facts_that_swap_their_names_give_the_same_value_in_either_order() -> None:
    def swapped(key: str, own: str, row: str) -> dict:
        fact = _row_named_fact(
            "bea_series_code_case", key=key, value=10.0, groupby_value_id=row
        )
        fact["dimensions"] = {"bea_nipa.series_code": own}
        fact["dimension_value_labels"] = {"bea_nipa.series_code": {own: "A038RC"}}
        return fact

    facts = [swapped("upper", "A038RC", "a038rc"), swapped("lower", "a038rc", "A038RC")]
    # The resolver sorts the facts it passes on, so compile each order directly.
    names = [
        target_spec_from_ledger_reference(
            tuple(order), _sum_hierarchy_reference(), country="us"
        )
        .hierarchy.dimensions[0]
        .value_id
        for order in (facts, facts[::-1])
    ]

    assert names == ["A038RC", "A038RC"]


@pytest.mark.parametrize("missing", ["row", "measure"])
def test_a_row_named_fact_must_label_both_of_its_names(missing: str) -> None:
    fact = _row_named_fact("ssi_area_and_category", key="unlabelled", value=10.0)
    if missing == "row":
        fact["layout"] = {**fact["layout"], "groupby_value_label": None}
    else:
        fact["dimension_value_labels"] = {"ssi_category": {}}

    with pytest.raises(LedgerHierarchyMetadataError, match="requires exactly one"):
        compile_ledger_target_references(
            [fact], [_sum_hierarchy_reference()], country="us"
        )


@pytest.mark.parametrize("missing", ["row", "measure"])
def test_every_row_named_fact_must_label_both_of_its_names(missing: str) -> None:
    """The facts share "aged", so nothing else reads the missing label."""
    labelled = _row_named_fact("ssi_area_and_category", key="all-areas", value=10.0)
    unlabelled = _row_named_fact(
        "ssi_area_and_category",
        key="united-states",
        value=20.0,
        groupby_value_id="united_states_aged",
        groupby_value_label=None if missing == "row" else "United States aged SSI",
    )
    if missing == "measure":
        unlabelled["dimension_value_labels"] = {"ssi_category": {}}

    with pytest.raises(LedgerHierarchyMetadataError, match="requires exactly one"):
        compile_ledger_target_references(
            [labelled, unlabelled], [_sum_hierarchy_reference()], country="us"
        )


def test_one_facts_row_name_cannot_relabel_what_another_measures() -> None:
    row_named = _row_named_fact("bea_series_code_case", key="row", value=10.0)
    measured = _row_named_fact("bea_series_code_case", key="measured", value=20.0)
    measured["dimensions"] = {"bea_nipa.series_code": "a038rc"}
    measured["dimension_value_labels"] = {
        "bea_nipa.series_code": {"a038rc": "Another series"}
    }
    measured["layout"] = {"record_set_id": "irs_soi.ty2023.table_1_1"}

    with pytest.raises(LedgerHierarchyMetadataError, match="conflicting labels"):
        compile_ledger_target_references(
            [row_named, measured], [_sum_hierarchy_reference()], country="us"
        )


#: Facts exactly as Chronicle builds them. Two are from Belgium's pinned feed:
#: Eurostat's household income tax and one SFPD pension amount band. The third is
#: the ONS count of five-year-olds in the North East, from the UK's pinned
#: packages. Their rows' names say nothing about what they measure.
_ROW_ID_FACTS = {
    fact["layout"]["source_row_id"]: fact
    for fact in json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "fixtures"
            / "chronicle_row_id_facts.json"
        ).read_text(encoding="utf-8")
    )
}


@pytest.mark.parametrize(
    ("country", "row_id", "groupby_id", "value_id", "label"),
    [
        (
            "be",
            "d51a_c1_be",
            "na_item",
            "D51A_C1",
            "National accounts indicator (ESA 2010)",
        ),
        (
            "be",
            "p58.panel1.row2.category1",
            "sfpd.monthly_amount_band",
            "0,01 - 124,99",
            "Schijf van maandbedrag (EUR)",
        ),
        ("uk", "e12000001", "age", "5", "Age"),
    ],
)
def test_a_real_fact_whose_row_name_is_only_an_id_takes_its_measured_value(
    country: str, row_id: str, groupby_id: str, value_id: str, label: str
) -> None:
    """microcosm#2280: 31,446 of the 87,112 facts in Belgium's feed are like these.

    So are the ONS facts by area for 2023 and 2024. Without this rule, 171 UK
    population targets can't compile for those years.
    """
    fact = _ROW_ID_FACTS[row_id]
    assert fact["layout"]["groupby_value_id"] == row_id
    assert fact["layout"]["groupby_ordinal"] is not None

    (spec,) = compile_ledger_target_references(
        [fact],
        [
            _exact_agi_reference(
                name=row_id,
                ledger_selector={},
                ledger_fact_key=fact["aggregate_fact_key"],
                entity=fact["entity"]["name"],
                measure="amount",
                period=fact["period"]["value"],
            )
        ],
        country=country,
    ).specs

    assert spec.value == fact["value"]
    assert spec.hierarchy is not None
    # Readers of the metadata get what the fact measures. The row stays on record.
    assert spec.metadata["ledger_layout_groupby_value_id"] == value_id
    assert spec.metadata["ledger_layout_groupby_value_label"] == value_id
    assert f".{row_id}." in spec.metadata["ledger_source_record_id"]
    first, *others = spec.hierarchy.dimensions
    # The row's position says nothing about the value, so it has no rank.
    assert first == HierarchyDimension(
        id=groupby_id, label=label, value_id=value_id, value_label=value_id
    )
    assert [dimension.id for dimension in others] == sorted(
        set(fact["dimensions"]) - {groupby_id}
    )


def _row_id_fact(
    key: str,
    *,
    own: str,
    row: str | int,
    source_row_id: str | int | None,
    **overrides,
) -> dict:
    fact = _loan_type_fact(
        key,
        own=own,
        row=row,
        value_labels=overrides.pop("value_labels", {own: f"Type {own}"}),
        **overrides,
    )
    fact["layout"] = {**fact["layout"], "groupby_ordinal": 3}
    if source_row_id is not None:
        fact["layout"]["source_row_id"] = source_row_id
    return fact


@pytest.mark.parametrize(
    "conflicting",
    [
        _row_id_fact("no-source-row", own="a", row="r1", source_row_id=None),
        _row_id_fact("blank-source-row", own="a", row="r1", source_row_id=" "),
        _row_id_fact("another-source-row", own="a", row="r1", source_row_id="r2"),
        _row_id_fact(
            "listed",
            own="a",
            row="b",
            source_row_id="b",
            value_labels={"a": "Type a", "b": "Type b"},
        ),
        _row_id_fact(
            "listed-without-label",
            own="a",
            row="b",
            source_row_id="b",
            value_labels={"a": "Type a", "b": None},
        ),
        _row_id_fact(
            "listed-with-spaces",
            own="a",
            row=" b ",
            source_row_id=" b ",
            value_labels={"a": "Type a", " b ": "Type b"},
        ),
        _row_id_fact(
            "listed-without-spaces",
            own="a",
            row=" b ",
            source_row_id=" b ",
            value_labels={"a": "Type a", "b": "Type b"},
        ),
        _row_id_fact("spaced-source-row", own="a", row="b", source_row_id=" b "),
        _row_id_fact("numeric-row", own="a", row=1, source_row_id="1"),
        _row_id_fact("numeric-source-row", own="a", row="1", source_row_id=1),
        _row_id_fact("numeric-ids", own="a", row=1, source_row_id=1),
    ],
    ids=lambda fact: fact["legacy_fact_key"].rsplit(":")[-1],
)
def test_a_row_name_that_is_not_only_an_id_is_still_refused(conflicting: dict) -> None:
    with pytest.raises(LedgerHierarchyMetadataError, match="conflicting values"):
        compile_ledger_target_references(
            [conflicting], [_sum_hierarchy_reference()], country="us"
        )


@pytest.mark.parametrize("blank", ["", " "])
def test_a_blank_row_id_names_nothing_and_changes_no_metadata(blank: str) -> None:
    """Such a fact compiled before microcosm#2281, with its layout's own metadata."""

    fact = _row_id_fact("blank-ids", own="a", row=blank, source_row_id=blank)
    (spec,) = compile_ledger_target_references(
        [fact], [_sum_hierarchy_reference()], country="us"
    ).specs

    assert spec.hierarchy is not None
    assert spec.metadata.get("ledger_layout_groupby_value_id", "") == blank
    label = fact["layout"]["groupby_value_label"]
    assert label != "Type a"
    assert spec.metadata["ledger_layout_groupby_value_label"] == label


@pytest.mark.parametrize("shape", sorted(_ROW_NAMED_FACTS))
def test_a_row_name_that_fits_wins_even_when_it_is_the_rows_id(shape: str) -> None:
    """In all 346 such facts of the pinned US feed, it is."""
    layout = _ROW_NAMED_FACTS[shape][3]
    plain = _row_named_fact(shape, key=shape, value=10.0)
    with_id = _row_named_fact(
        shape, key=shape, value=10.0, source_row_id=layout["groupby_value_id"]
    )

    specs = [
        compile_ledger_target_references(
            [fact], [_sum_hierarchy_reference()], country="us"
        ).specs
        for fact in (plain, with_id)
    ]

    assert specs[0] == specs[1]
    (spec,) = specs[1]
    assert spec.hierarchy.dimensions[0].value_id == layout["groupby_value_id"]
    assert spec.hierarchy.dimensions[0].value_rank == layout["groupby_ordinal"]
    assert spec.metadata["ledger_layout_groupby_value_id"] == layout["groupby_value_id"]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("rows", [("r1", "r2"), ("r1", "r1")])
@pytest.mark.parametrize("second", ["a", "b"])
def test_facts_named_by_row_ids_share_only_what_they_measure(
    rows: tuple[str, str], second: str, reverse: bool
) -> None:
    facts = [
        _row_id_fact("first", own="a", row=rows[0], source_row_id=rows[0]),
        _row_id_fact("second", own=second, row=rows[1], source_row_id=rows[1]),
    ]

    # The resolver sorts the facts it passes on, so compile each order directly.
    spec = target_spec_from_ledger_reference(
        tuple(facts[::-1] if reverse else facts),
        _sum_hierarchy_reference(),
        country="us",
    )

    assert spec.value == 20.0
    assert spec.hierarchy is not None
    varying = spec.metadata.get("ledger_aggregation_varying_dimensions")
    if second == "a":
        assert spec.hierarchy.dimensions == (
            HierarchyDimension(
                id="loan_type", label="Loan type", value_id="a", value_label="Type a"
            ),
        )
        assert varying is None
    else:
        assert spec.hierarchy.dimensions == ()
        assert varying == '["loan_type"]'


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("second_row", "order"),
    [("r1", ["loan_type", "area"]), ("r2", ["area", "loan_type"])],
)
def test_the_group_by_dimension_comes_first_only_when_the_rows_share_an_id(
    second_row: str, order: list[str], reverse: bool
) -> None:
    facts = [
        _row_id_fact(
            key,
            own="a",
            row=row,
            source_row_id=row,
            dimensions={"area": "north"},
            dimension_labels={"loan_type": "Loan type", "area": "Area"},
            dimension_value_labels={"area": {"north": "North"}},
        )
        for key, row in (("first", "r1"), ("second", second_row))
    ]

    spec = target_spec_from_ledger_reference(
        tuple(facts[::-1] if reverse else facts),
        _sum_hierarchy_reference(),
        country="us",
    )

    assert spec.hierarchy is not None
    assert [dimension.id for dimension in spec.hierarchy.dimensions] == order
    assert {dimension.value_rank for dimension in spec.hierarchy.dimensions} == {None}


@pytest.mark.parametrize("reverse", [False, True])
def test_a_row_id_fact_and_a_row_named_fact_share_what_both_measure(
    reverse: bool,
) -> None:
    named = _row_named_fact("ssi_area_and_category", key="named", value=10.0)
    by_id = _row_named_fact(
        "ssi_area_and_category",
        key="by-id",
        value=20.0,
        groupby_value_id="table3.row9",
        groupby_value_label="Row 9",
        source_row_id="table3.row9",
    )

    spec = target_spec_from_ledger_reference(
        (by_id, named) if reverse else (named, by_id),
        _sum_hierarchy_reference(),
        country="us",
    )

    assert spec.hierarchy is not None
    assert spec.hierarchy.dimensions == (
        HierarchyDimension(
            id="ssi_category",
            label="SSI eligibility category",
            value_id="aged",
            value_label="Aged",
        ),
    )
    assert "ledger_aggregation_varying_dimensions" not in spec.metadata


@pytest.mark.parametrize(("own", "row"), [("aged", "ohio_aged"), ("M", "m")])
def test_a_misleading_row_name_yields_to_the_measured_value(own: str, row: str) -> None:
    """The cost of the rule: without ``source_row_id``, both facts are refused."""
    fact = _row_id_fact("misleading", own=own, row=row, source_row_id=row)

    (spec,) = compile_ledger_target_references(
        [fact], [_sum_hierarchy_reference()], country="us"
    ).specs

    assert spec.hierarchy is not None
    assert spec.hierarchy.dimensions == (
        HierarchyDimension(
            id="loan_type", label="Loan type", value_id=own, value_label=f"Type {own}"
        ),
    )


def test_a_row_id_fact_must_label_what_it_measures() -> None:
    fact = _row_id_fact(
        "unlabelled", own="a", row="r1", source_row_id="r1", value_labels={}
    )

    with pytest.raises(LedgerHierarchyMetadataError, match="requires exactly one"):
        compile_ledger_target_references(
            [fact], [_sum_hierarchy_reference()], country="us"
        )


def test_multi_fact_hierarchy_merges_canonical_scalar_dimension_and_layout_value() -> (
    None
):
    int_fact = _hierarchy_member_fact(
        "scalar-int",
        value=10.0,
        dimensions={"tier": 1, "sex": "female"},
        dimension_labels={"tier": "Tier", "sex": "Sex"},
        dimension_value_labels={"tier": {"1": "Tier 1"}, "sex": {"female": "Female"}},
        layout={"record_set_id": "irs_soi.ty2023.table_1_1"},
    )
    layout_fact = _hierarchy_member_fact(
        "scalar-layout",
        value=20.0,
        dimensions={"sex": "male"},
        dimension_labels={"sex": "Sex"},
        dimension_value_labels={"sex": {"male": "Male"}},
        layout={
            "record_set_id": "irs_soi.ty2023.table_1_1",
            "groupby_dimension": "tier",
            "groupby_value_id": "1",
            "groupby_dimension_label": "Tier",
            "groupby_value_label": "Tier 1",
            "measure_id": "adjusted_gross_income",
        },
    )

    (spec,) = compile_ledger_target_references(
        [int_fact, layout_fact], [_sum_hierarchy_reference()], country="us"
    ).specs

    assert spec.hierarchy is not None
    assert spec.hierarchy.dimensions == (
        HierarchyDimension(
            id="tier",
            label="Tier",
            value_id="1",
            value_label="Tier 1",
            value_rank=None,
        ),
    )
    assert spec.metadata["ledger_aggregation_varying_dimensions"] == '["sex"]'


def test_multi_fact_hierarchy_preserves_groupby_order_rank_and_layout_only_labels() -> (
    None
):
    first = _hierarchy_member_fact(
        "rank-first",
        value=10.0,
        dimensions={"aaa_common": "x", "sex": "female"},
        dimension_labels={"aaa_common": "Common", "sex": "Sex"},
        dimension_value_labels={
            "aaa_common": {"x": "Value X"},
            "sex": {"female": "Female"},
        },
        layout={
            "record_set_id": "irs_soi.ty2023.table_1_1",
            "groupby_dimension": "zzz_band",
            "groupby_value_id": "b1",
            "groupby_dimension_label": "Band",
            "groupby_value_label": "Band 1",
            "groupby_ordinal": 2,
            "measure_id": "adjusted_gross_income",
        },
    )
    second = _hierarchy_member_fact(
        "rank-second",
        value=20.0,
        dimensions={"aaa_common": "x", "sex": "male"},
        dimension_labels={"aaa_common": "Common", "sex": "Sex"},
        dimension_value_labels={
            "aaa_common": {"x": "Value X"},
            "sex": {"male": "Male"},
        },
        layout={
            "record_set_id": "irs_soi.ty2023.table_1_1",
            "groupby_dimension": "zzz_band",
            "groupby_value_id": "b1",
            "groupby_dimension_label": "Band",
            "groupby_value_label": "Band 1",
            "groupby_ordinal": 2,
            "measure_id": "adjusted_gross_income",
        },
    )

    (spec,) = compile_ledger_target_references(
        [first, second], [_sum_hierarchy_reference()], country="us"
    ).specs

    assert spec.hierarchy is not None
    assert spec.hierarchy.dimensions == (
        HierarchyDimension(
            id="zzz_band",
            label="Band",
            value_id="b1",
            value_label="Band 1",
            value_rank=2,
        ),
        HierarchyDimension(
            id="aaa_common",
            label="Common",
            value_id="x",
            value_label="Value X",
            value_rank=None,
        ),
    )
    assert spec.metadata["ledger_aggregation_varying_dimensions"] == '["sex"]'


def test_direct_hierarchy_requires_chronicle_fact_label() -> None:
    fact = _consumer_fact_row(label="")

    with pytest.raises(ValueError, match="requires a non-empty label"):
        compile_ledger_target_references([fact], [_exact_agi_reference()], country="us")


def test_hierarchy_requires_chronicle_dimension_label() -> None:
    fact = _consumer_fact_row(
        dimensions={"filing_status": "single"},
        dimension_labels={
            "us:statutes/26/62#adjusted_gross_income": ("Adjusted gross income band")
        },
        dimension_value_labels={"filing_status": {"single": "Single return"}},
    )

    with pytest.raises(ValueError, match="dimension 'filing_status'.*non-empty label"):
        compile_ledger_target_references([fact], [_exact_agi_reference()], country="us")


def test_hierarchy_requires_chronicle_dimension_value_label() -> None:
    fact = _consumer_fact_row(
        dimensions={"filing_status": "single"},
        dimension_labels={
            "filing_status": "Filing status",
            "us:statutes/26/62#adjusted_gross_income": ("Adjusted gross income band"),
        },
        dimension_value_labels={},
    )

    with pytest.raises(
        ValueError,
        match="dimension 'filing_status' value 'single'.*non-empty label",
    ):
        compile_ledger_target_references([fact], [_exact_agi_reference()], country="us")


def test_hierarchy_rejects_conflicting_chronicle_dimension_labels() -> None:
    first = _consumer_fact_row(value=10.0)
    second = _consumer_fact_row(
        aggregate_fact_key="ledger.aggregate_fact.v2:second-label",
        legacy_fact_key="ledger.fact.v1:second-label",
        semantic_fact_key="ledger.semantic_fact.v2:second-label",
        lineage={"source_record_id": "irs_soi.second-label"},
        value=20.0,
        dimension_labels={
            "us:statutes/26/62#adjusted_gross_income": "AGI interval",
            "income_range": "Income range",
            "filing_status": "Filing status",
        },
    )

    with pytest.raises(ValueError, match="has conflicting labels"):
        compile_ledger_target_references(
            [first, second],
            [_exact_agi_reference(value_operation="sum")],
            country="us",
        )


def test_hierarchy_rejects_conflicting_chronicle_dimension_value_labels() -> None:
    first = _consumer_fact_row(value=10.0)
    second_labels = dict(first["dimension_value_labels"])
    second_labels["income_range"] = {"all": "Every income range"}
    second = _consumer_fact_row(
        aggregate_fact_key="ledger.aggregate_fact.v2:second-value-label",
        legacy_fact_key="ledger.fact.v1:second-value-label",
        semantic_fact_key="ledger.semantic_fact.v2:second-value-label",
        lineage={"source_record_id": "irs_soi.second-value-label"},
        value=20.0,
        dimension_value_labels=second_labels,
    )

    with pytest.raises(ValueError, match="value 'all' has conflicting labels"):
        compile_ledger_target_references(
            [first, second],
            [_exact_agi_reference(value_operation="sum")],
            country="us",
        )


_AGI_DIMENSION = "us:statutes/26/62#adjusted_gross_income"


def _chronicle_agi_row(rows):
    (row,) = (
        row
        for row in rows
        if row["observed_measure"]["source_measure_id"] == "adjusted_gross_income"
    )
    return row


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from _strings(key)
            yield from _strings(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _strings(child)


def _compiled_agi_target(rows):
    (spec,) = compile_ledger_target_references(
        rows, [_exact_agi_reference()], country="us"
    ).specs
    assert spec.hierarchy is not None
    return spec


def test_chronicle_v5_fact_hierarchy_takes_chronicle_label_not_package_wording():
    """Each value keeps Chronicle's one label (chronicle#377).

    Chronicle's v5 sample row labels the AGI value ``all`` "All returns,
    total" and keeps the IRS package's "All returns" in
    ``package_dimension_value_labels``. The compiled target carries only
    Chronicle's label.
    """
    rows = chronicle_v5_fact_rows()
    v5_row = _chronicle_agi_row(rows)
    package_wording = v5_row[PACKAGE_DIMENSION_VALUE_LABELS][_AGI_DIMENSION]["all"]
    chronicle_label = v5_row["dimension_value_labels"][_AGI_DIMENSION]["all"]
    assert (package_wording, chronicle_label) == ("All returns", "All returns, total")

    spec = _compiled_agi_target(rows)

    groupby = spec.hierarchy.dimensions[0]
    assert (groupby.id, groupby.value_id, groupby.value_label) == (
        _AGI_DIMENSION,
        "all",
        chronicle_label,
    )
    assert spec.metadata["ledger_layout_groupby_value_label"] == chronicle_label
    assert package_wording not in set(_strings(asdict(spec)))


def test_chronicle_v4_fact_hierarchy_keeps_v4_label():
    """A real v4 row still compiles, with the label its own v4 row carries.

    Chronicle's sample row from just before chronicle#377 labels the AGI value
    ``all`` "All returns" in ``dimension_value_labels`` and
    ``layout.groupby_value_label``. The same fact as a v5 row compiles to the
    same target except that label.
    """
    v4_rows = chronicle_v4_fact_rows()
    v4_label = _chronicle_agi_row(v4_rows)["dimension_value_labels"][_AGI_DIMENSION][
        "all"
    ]
    assert v4_label == "All returns"

    v4_spec = _compiled_agi_target(v4_rows)
    v5_spec = _compiled_agi_target(chronicle_v5_fact_rows())

    groupby = v4_spec.hierarchy.dimensions[0]
    assert (groupby.id, groupby.value_id, groupby.value_label) == (
        _AGI_DIMENSION,
        "all",
        v4_label,
    )
    assert v4_spec.metadata["ledger_layout_groupby_value_label"] == v4_label
    assert v4_spec.value == v5_spec.value
    assert v4_spec.metadata["ledger_fact_key"] == v5_spec.metadata["ledger_fact_key"]
    assert v5_spec.hierarchy.dimensions[0].value_label == "All returns, total"


@pytest.mark.parametrize(
    "malformed",
    [value for _case, value in MALFORMED_PACKAGE_DIMENSION_VALUE_LABELS],
    ids=[case for case, _value in MALFORMED_PACKAGE_DIMENSION_VALUE_LABELS],
)
def test_hierarchy_refuses_malformed_package_dimension_value_labels(
    malformed,
) -> None:
    """A selected v5 fact's package wording must be shaped as the v5 schema says.

    The v5 schema gives ``package_dimension_value_labels`` the shape it gives
    ``dimension_value_labels``: dimension id, then value id, then non-empty
    text. Compilation refuses any other shape.
    """
    rows = chronicle_v5_fact_rows()
    _chronicle_agi_row(rows)[PACKAGE_DIMENSION_VALUE_LABELS] = deepcopy(malformed)

    with pytest.raises(
        LedgerHierarchyMetadataError, match="package_dimension_value_labels"
    ):
        compile_ledger_target_references(rows, [_exact_agi_reference()], country="us")


def test_hierarchy_refuses_malformed_package_wording_under_an_unselected_dimension():
    """Every entry is checked, not only the selected dimension's.

    Microcosm reads ``dimension_value_labels`` only at the dimensions and
    values a target selects; the package-wording check walks the whole field,
    because nothing reads it at any one entry.
    """
    rows = chronicle_v5_fact_rows()
    agi_row = _chronicle_agi_row(rows)
    agi_row[PACKAGE_DIMENSION_VALUE_LABELS] = {
        **agi_row[PACKAGE_DIMENSION_VALUE_LABELS],
        "unselected.dimension": {"some_value": "   "},
    }
    assert "unselected.dimension" not in agi_row["dimensions"]

    with pytest.raises(
        LedgerHierarchyMetadataError,
        match="dimension 'unselected.dimension' value 'some_value'",
    ):
        compile_ledger_target_references(rows, [_exact_agi_reference()], country="us")


@pytest.mark.parametrize(
    "empty",
    [{}, {_AGI_DIMENSION: {}}],
    ids=["no_dimensions", "dimension_without_values"],
)
def test_hierarchy_accepts_empty_package_dimension_value_labels(empty) -> None:
    """The v5 schema accepts an empty object at either level, and so does Microcosm."""
    rows = chronicle_v5_fact_rows()
    _chronicle_agi_row(rows)[PACKAGE_DIMENSION_VALUE_LABELS] = deepcopy(empty)

    spec = _compiled_agi_target(rows)

    assert spec.hierarchy.dimensions[0].value_label == "All returns, total"


def test_multi_fact_hierarchy_requires_explicit_microcosm_target_label() -> None:
    first = _consumer_fact_row(value=10.0)
    second = _consumer_fact_row(
        aggregate_fact_key="ledger.aggregate_fact.v2:second-target-label",
        legacy_fact_key="ledger.fact.v1:second-target-label",
        semantic_fact_key="ledger.semantic_fact.v2:second-target-label",
        lineage={"source_record_id": "irs_soi.second-target-label"},
        value=20.0,
    )
    seed = _exact_agi_reference().hierarchy
    assert seed is not None
    reference = _exact_agi_reference(
        value_operation="sum",
        hierarchy=CalibrationHierarchySeed(seed.provider, seed.category),
    )

    with pytest.raises(ValueError, match="require an explicit Microcosm target label"):
        compile_ledger_target_references([first, second], [reference], country="us")


def test_restamped_hierarchy_requires_explicit_microcosm_target_label() -> None:
    fact = _consumer_fact_row_for_period(2022, value=100.0)
    seed = _exact_agi_reference().hierarchy
    assert seed is not None
    reference = _exact_agi_reference(
        period=2023,
        period_match_policy="latest_not_after",
        hierarchy=CalibrationHierarchySeed(seed.provider, seed.category),
    )

    with pytest.raises(ValueError, match="require an explicit Microcosm target label"):
        compile_ledger_target_references([fact], [reference], country="us")


def test_hierarchy_rejects_unlabelled_unknown_geography() -> None:
    fact = _consumer_fact_row(
        geography={"level": "country", "id": "unknown-country", "name": ""}
    )

    with pytest.raises(ValueError, match="authoritative geography catalog"):
        target_spec_from_ledger_reference(fact, _exact_agi_reference())


def test_hierarchy_catalog_rejects_blank_declared_target_label() -> None:
    hierarchy = {
        "providers": {"irs": {"label": "Internal Revenue Service"}},
        "categories": {"irs.income": {"label": "Income", "provider_id": "irs"}},
        "target_labels": {"irs.agi": ""},
    }

    with pytest.raises(ValueError, match="has an empty target label"):
        hierarchy_seed_from_catalog(
            hierarchy,
            "irs.income",
            target_id="irs.agi",
        )


def _linear_combination_fact(
    *,
    key: str,
    value: float,
    measure_id: str,
    band: str,
    geography_id: str = "E92000001",
    geography_level: str = "country",
    period: int = 2025,
):
    fact = _consumer_fact_row_for_period(period, value=value)
    fact["aggregate_fact_key"] = f"ledger.aggregate_fact.v2:{key}"
    fact["semantic_fact_key"] = f"ledger.semantic_fact.v2:{key}"
    fact["legacy_fact_key"] = f"ledger.fact.v1:{key}"
    fact["dimensions"] = {"council_tax_band": band}
    fact["layout"] = {**fact["layout"], "measure_id": measure_id}
    fact["observed_measure"] = {
        **fact.get("observed_measure", {}),
        "source_measure_id": measure_id,
    }
    fact["geography"] = {"level": geography_level, "id": geography_id}
    return fact


def _occupied_band_a_reference(**overrides):
    base = dict(
        name="occupied band A",
        ledger_selector={
            "source_name": "irs_soi",
            "geography_level": "country",
            "geography_id": "E92000001",
        },
        value_operation="linear_combination",
        value_operands=(
            {
                "weight": 1,
                "source_measure_id": "line_07",
                "dimension_values": {"council_tax_band": "A"},
                "label": "line_07[A]",
            },
            {
                "weight": 1,
                "source_measure_id": "line_07",
                "dimension_values": {"council_tax_band": "A-"},
                "label": "line_07[A-]",
            },
            {
                "weight": -1,
                "source_measure_id": "line_11",
                "dimension_values": {"council_tax_band": "A"},
            },
            {
                "weight": -1,
                "source_measure_id": "line_15",
                "dimension_values": {"council_tax_band": "A"},
            },
        ),
        entity="household",
        measure="council_tax/band_a",
        period=2025,
    )
    base.update(overrides)
    return LedgerTargetReference(**base)


def _occupied_band_a_facts():
    return [
        _linear_combination_fact(
            key="l7a", value=6_000, measure_id="line_07", band="A"
        ),
        _linear_combination_fact(key="l7am", value=17, measure_id="line_07", band="A-"),
        _linear_combination_fact(key="l11a", value=60, measure_id="line_11", band="A"),
        _linear_combination_fact(key="l15a", value=140, measure_id="line_15", band="A"),
        _linear_combination_fact(
            key="l7b", value=5_000, measure_id="line_07", band="B"
        ),
    ]


def test__given_signed_single_fact_operands__then_linear_combination_compiles() -> None:
    facts = _occupied_band_a_facts()
    registry = compile_ledger_target_references(
        facts, [_occupied_band_a_reference()], country="uk"
    )

    spec = registry.specs[0]
    assert spec.value == 6_000 + 17 - 60 - 140
    assert spec.metadata["ledger_value_operation"] == "linear_combination"
    assert spec.metadata["ledger_value_formula"] == (
        "+line_07[A] +line_07[A-] -line_11[council_tax_band=A] "
        "-line_15[council_tax_band=A]"
    )
    assert json.loads(spec.metadata["ledger_member_fact_keys"]) == [
        "ledger.aggregate_fact.v2:l7a",
        "ledger.aggregate_fact.v2:l7am",
        "ledger.aggregate_fact.v2:l11a",
        "ledger.aggregate_fact.v2:l15a",
    ]


def test__given_member_set_operands__then_linear_combination_sums_each_operand() -> (
    None
):
    """A region row composed from its authorities: sum(line 7) - sum(line 11)."""

    authorities = ("E06000001", "E06000002", "E06000003")
    facts = []
    for index, code in enumerate(authorities):
        facts.append(
            _linear_combination_fact(
                key=f"l7-{code}",
                value=1_000 * (index + 1),
                measure_id="line_07",
                band="A",
                geography_id=code,
                geography_level="local_authority",
            )
        )
        facts.append(
            _linear_combination_fact(
                key=f"l11-{code}",
                value=10 * (index + 1),
                measure_id="line_11",
                band="A",
                geography_id=code,
                geography_level="local_authority",
            )
        )
    facts.append(
        _linear_combination_fact(
            key="l7-other",
            value=99_999,
            measure_id="line_07",
            band="A",
            geography_id="E06000004",
            geography_level="local_authority",
        )
    )
    reference = LedgerTargetReference(
        name="mhclg.council_tax_stock.band_a@E12000001",
        ledger_selector={
            "source_name": "irs_soi",
            "geography_level": "local_authority",
            "geography_id": list(authorities),
            "dimension_values": {"council_tax_band": "A"},
        },
        value_operation="linear_combination",
        value_operands=(
            {
                "weight": 1,
                "source_measure_id": "line_07",
                "expected_member_count": 3,
                "label": "sum(line_07)",
            },
            {
                "weight": -1,
                "source_measure_id": "line_11",
                "expected_member_count": 3,
                "label": "sum(line_11)",
            },
        ),
        entity="household",
        measure="council_tax/band_a",
        period=2025,
    )

    registry = compile_ledger_target_references(facts, [reference], country="uk")

    spec = registry.specs[0]
    assert spec.value == (1_000 + 2_000 + 3_000) - (10 + 20 + 30)
    assert spec.metadata["ledger_value_formula"] == "+sum(line_07) -sum(line_11)"
    assert len(json.loads(spec.metadata["ledger_member_fact_keys"])) == 6


def test__given_member_set_without_declared_count__then_linear_combination_refuses() -> (
    None
):
    facts = [
        _linear_combination_fact(
            key=f"l7-{code}",
            value=1,
            measure_id="line_07",
            band="A",
            geography_id=code,
            geography_level="local_authority",
        )
        for code in ("E06000001", "E06000002")
    ]
    reference = LedgerTargetReference(
        name="undeclared members",
        ledger_selector={
            "source_name": "irs_soi",
            "geography_level": "local_authority",
            "geography_id": ["E06000001", "E06000002"],
        },
        value_operation="linear_combination",
        value_operands=({"weight": 1, "source_measure_id": "line_07"},),
        entity="household",
        measure="council_tax/band_a",
        period=2025,
    )

    with pytest.raises(ValueError, match="declare expected_member_count"):
        compile_ledger_target_references(facts, [reference], country="uk")


def test__given_missing_member__then_linear_combination_refuses() -> None:
    facts = _occupied_band_a_facts()
    reference = _occupied_band_a_reference(
        value_operands=(
            {
                "weight": 1,
                "source_measure_id": "line_07",
                "dimension_values": {"council_tax_band": "A"},
                "expected_member_count": 2,
            },
        )
    )

    with pytest.raises(ValueError, match="expected 2 members"):
        compile_ledger_target_references(facts, [reference], country="uk")


def test__given_operand_without_a_match__then_linear_combination_refuses() -> None:
    facts = _occupied_band_a_facts()
    reference = _occupied_band_a_reference(
        value_operands=(
            {
                "weight": 1,
                "source_measure_id": "line_07",
                "dimension_values": {"council_tax_band": "A"},
            },
            {
                "weight": -1,
                "source_measure_id": "line_99",
                "dimension_values": {"council_tax_band": "A"},
            },
        )
    )

    with pytest.raises(ValueError, match="matched no eligible Ledger fact"):
        compile_ledger_target_references(facts, [reference], country="uk")


def test__given_overlapping_operands__then_linear_combination_refuses() -> None:
    facts = _occupied_band_a_facts()
    reference = _occupied_band_a_reference(
        value_operands=(
            {
                "weight": 1,
                "source_measure_id": "line_07",
                "dimension_values": {"council_tax_band": "A"},
            },
            {
                "weight": 1,
                "dimension_values": {"council_tax_band": "A"},
                "source_measure_id": "line_07",
            },
        )
    )

    with pytest.raises(ValueError, match="operand selectors must be disjoint"):
        compile_ledger_target_references(facts, [reference], country="uk")


def test__given_operands_at_different_periods__then_linear_combination_refuses() -> (
    None
):
    facts = [
        _linear_combination_fact(key="l7a", value=100, measure_id="line_07", band="A"),
        _linear_combination_fact(
            key="l11a", value=1, measure_id="line_11", band="A", period=2024
        ),
    ]
    reference = _occupied_band_a_reference(
        value_operands=(
            {
                "weight": 1,
                "source_measure_id": "line_07",
                "dimension_values": {"council_tax_band": "A"},
            },
            {
                "weight": -1,
                "source_measure_id": "line_11",
                "dimension_values": {"council_tax_band": "A"},
            },
        )
    )

    with pytest.raises(ValueError, match="same latest period"):
        compile_ledger_target_references(facts, [reference], country="uk")


def test__given_negative_result__then_linear_combination_refuses() -> None:
    facts = _occupied_band_a_facts()
    reference = _occupied_band_a_reference(
        value_operands=(
            {
                "weight": 1,
                "source_measure_id": "line_11",
                "dimension_values": {"council_tax_band": "A"},
            },
            {
                "weight": -1,
                "source_measure_id": "line_07",
                "dimension_values": {"council_tax_band": "A"},
            },
        )
    )

    with pytest.raises(ValueError, match="produced invalid value"):
        compile_ledger_target_references(facts, [reference], country="uk")


@pytest.mark.parametrize(
    ("operands", "message"),
    [
        ((), "at least one weighted operand"),
        (({"source_measure_id": "line_07"},), "finite nonzero numeric weight"),
        (
            ({"weight": 0, "source_measure_id": "line_07"},),
            "finite nonzero numeric weight",
        ),
        (({"weight": 1},), "declares no selector overlay"),
        (
            (
                {
                    "weight": 1,
                    "source_measure_id": "line_07",
                    "expected_member_count": 0,
                },
            ),
            "expected_member_count must be a positive integer",
        ),
    ],
)
def test__given_malformed_operands__then_linear_combination_reference_refuses(
    operands, message
) -> None:
    with pytest.raises(ValueError, match=message):
        _occupied_band_a_reference(value_operands=operands)


def _composed_region_reference(**overrides):
    seed = _exact_agi_reference().hierarchy
    assert seed is not None
    values = dict(
        name="mhclg.council_tax_stock.band_a@E12000001",
        ledger_selector={
            "source_name": "irs_soi",
            "geography_level": "local_authority",
            "geography_id": ["E06000001", "E06000002"],
            "dimension_values": {"council_tax_band": "A"},
        },
        value_operation="linear_combination",
        value_operands=(
            {"weight": 1, "source_measure_id": "line_07", "expected_member_count": 2},
            {"weight": -1, "source_measure_id": "line_11", "expected_member_count": 2},
        ),
        entity="household",
        measure="council_tax/band_a",
        period=2025,
        metadata={
            "geography_level": "region",
            "geography_id": "E12000001",
            "composed_from_level": "local_authority",
        },
        hierarchy=CalibrationHierarchySeed(
            seed.provider, seed.category, target_label="Band A occupied dwellings"
        ),
    )
    values.update(overrides)
    return LedgerTargetReference(**values)


def _composed_region_facts():
    facts = []
    for code, name in (("E06000001", "Hartlepool"), ("E06000002", "Middlesbrough")):
        for measure_id, value in (("line_07", 1_000), ("line_11", 10)):
            fact = _linear_combination_fact(
                key=f"{measure_id}-{code}",
                value=value,
                measure_id=measure_id,
                band="A",
                geography_id=code,
                geography_level="local_authority",
            )
            fact["geography"]["name"] = name
            fact["label"] = f"{name} band A {measure_id}"
            fact["layout"] = {
                **fact["layout"],
                "groupby_dimension": "geography",
                "groupby_dimension_label": "Geography",
                "groupby_value_id": code.lower(),
                "groupby_value_label": name,
            }
            fact["dimension_labels"] = {
                "council_tax_band": "Council tax band",
                "geography": "Geography",
            }
            fact["dimension_value_labels"] = {
                "council_tax_band": {"A": "Band A"},
                "geography": {code.lower(): name},
            }
            facts.append(fact)
    return facts


def test__given_composed_region_row__then_hierarchy_takes_the_declared_geography() -> (
    None
):
    registry = compile_ledger_target_references(
        _composed_region_facts(), [_composed_region_reference()], country="uk"
    )

    spec = registry.specs[0]
    assert spec.value == 2_000 - 20
    assert spec.hierarchy is not None
    assert spec.hierarchy.geography.level == "region"
    assert spec.hierarchy.geography.id == "E12000001"
    assert spec.hierarchy.geography.label == "North East"
    assert spec.metadata["ledger_geography_level"] == "region"
    assert spec.metadata["ledger_geography_id"] == "E12000001"
    assert spec.metadata["ledger_geography_name"] == "North East"
    assert spec.metadata["composed_from_level"] == "local_authority"


def test__given_composed_row_with_uncatalogued_geography__then_it_refuses() -> None:
    reference = _composed_region_reference(
        name="mhclg.council_tax_stock.band_a@E12999999",
        metadata={
            "geography_level": "region",
            "geography_id": "E12999999",
            "composed_from_level": "local_authority",
        },
    )

    with pytest.raises(ValueError, match="authoritative geography catalog"):
        compile_ledger_target_references(
            _composed_region_facts(), [reference], country="uk"
        )


def test__given_composed_row_members_at_another_grain__then_it_refuses() -> None:
    reference = _composed_region_reference(
        metadata={
            "geography_level": "region",
            "geography_id": "E12000001",
            "composed_from_level": "constituency",
        },
    )

    with pytest.raises(ValueError, match="must all sit at 'constituency'"):
        compile_ledger_target_references(
            _composed_region_facts(), [reference], country="uk"
        )


@pytest.fixture
def nz_composed_country_sum():
    facts = [
        {
            "aggregate_fact_key": f"ledger.aggregate_fact.v2:nzs-{code}",
            "aggregation": {"method": "sum"},
            "entity": {"name": "person"},
            "geography": {
                "id": f"nz-ta-{code:03}",
                "level": "local_authority",
                "name": f"Test territorial authority {code}",
            },
            "label": f"NZ Super recipients in test territorial authority {code}",
            "period": {"type": "month", "value": "2026-06"},
            "source": {"source_name": "msd"},
            "value": code,
        }
        for code in range(1, 67)
    ]
    reference = LedgerTargetReference(
        name="NZ Super recipients",
        ledger_selector={
            "aggregate_fact_key": [fact["aggregate_fact_key"] for fact in facts],
            "geography_id": [fact["geography"]["id"] for fact in facts],
        },
        value_operation="sum",
        expected_member_count=66,
        entity="person",
        measure="receives_nz_super",
        period="2026-06",
        metadata={
            "geography_level": "country",
            "geography_id": "NZ",
            "composed_from_level": "local_authority",
        },
        hierarchy=CalibrationHierarchySeed(
            provider=HierarchyNode(id="msd", label="Ministry of Social Development"),
            category=HierarchyCategory(
                id="superannuation", label="Superannuation", provider_id="msd"
            ),
            target_label="NZ Super recipients",
        ),
    )
    return facts, reference


def test_nz_composed_country_sum_uses_authoritative_geography(
    nz_composed_country_sum,
) -> None:
    facts, reference = nz_composed_country_sum
    (spec,) = compile_ledger_target_references(facts, [reference], country="nz").specs

    assert spec.value == 2_211
    assert spec.hierarchy is not None
    assert spec.hierarchy.geography.level == "country"
    assert spec.hierarchy.geography.id == "NZ"
    assert spec.hierarchy.geography.label == "New Zealand"
    assert spec.metadata["ledger_geography_level"] == "country"
    assert spec.metadata["ledger_geography_id"] == "NZ"
    assert spec.metadata["ledger_geography_name"] == "New Zealand"


def test_nz_composed_geography_requires_country_level(nz_composed_country_sum) -> None:
    facts, reference = nz_composed_country_sum
    reference = replace(
        reference, metadata={**reference.metadata, "geography_level": "region"}
    )

    with pytest.raises(LedgerHierarchyMetadataError, match="'region'/'NZ'"):
        compile_ledger_target_references(facts, [reference], country="nz")


def test_nz_composed_sum_refuses_duplicate_in_place_of_missing_member(
    nz_composed_country_sum,
) -> None:
    (first, _, *rest), reference = nz_composed_country_sum

    with pytest.raises(ValueError, match="Missing declared aggregate fact keys.*nzs-2"):
        compile_ledger_target_references(
            [first, first, *rest], [reference], country="nz"
        )


def test_nz_composed_sum_refuses_66_keys_covering_65_geographies(
    nz_composed_country_sum,
) -> None:
    facts, reference = nz_composed_country_sum
    facts[-1]["geography"] = facts[0]["geography"]

    assert len({fact["aggregate_fact_key"] for fact in facts}) == 66
    assert len({fact["geography"]["id"] for fact in facts}) == 65
    with pytest.raises(ValueError, match="[Dd]uplicate member geographies: 1"):
        compile_ledger_target_references(facts, [reference], country="nz")


@pytest.mark.parametrize("identifier", ["ledger_fact_key", "ledger_source_record_id"])
def test_nz_composed_sum_refuses_direct_fact_identifier(
    nz_composed_country_sum, identifier
) -> None:
    facts, reference = nz_composed_country_sum
    reference = replace(reference, **{identifier: facts[0]["aggregate_fact_key"]})

    with pytest.raises(ValueError, match=f"refuses direct .*{identifier}"):
        compile_ledger_target_references(facts, [reference], country="nz")


def test_nz_composed_sum_refuses_single_pre_resolved_fact(
    nz_composed_country_sum,
) -> None:
    facts, reference = nz_composed_country_sum

    with pytest.raises(ValueError, match="expected 66 members but resolved 1"):
        target_spec_from_ledger_reference(facts[0], reference, country="nz")


@pytest.mark.parametrize("country", ["uk", "us", "be"])
def test_nz_composed_geography_refused_in_non_nz_registries(
    nz_composed_country_sum, country
) -> None:
    facts, reference = nz_composed_country_sum

    with pytest.raises(
        LedgerHierarchyMetadataError,
        match=rf"'country'/'NZ'.*registry country '{country}'",
    ):
        compile_ledger_target_references(facts, [reference], country=country)


@pytest.mark.parametrize(
    ("record_set_id", "expected"),
    [
        (
            "scotgov.ctaxbase2025.chargeable_dwellings.scotland",
            "scotgov.ctaxbase.chargeable_dwellings.scotland",
        ),
        (
            "mhclg.ctb2023.line_07.chargeable_dwellings_adjusted_for_disabled_relief",
            "mhclg.ctb.line_07.chargeable_dwellings_adjusted_for_disabled_relief",
        ),
        ("welshgov.ct1.fy2025.a1", "welshgov.ct1.a1"),
        ("irs_soi.ty2023.table_1_1", "irs_soi.table_1_1"),
        ("ons.pipr.june2026.average_rent_by_area", "ons.pipr.average_rent_by_area"),
        # SIC 2007 is a classification revision, not a vintage: it keeps its year.
        ("dwp.uc_households.sic2007_division", "dwp.uc_households.sic2007_division"),
        # Successive mid-year-estimate vintages are one series (road-fuel anchors).
        ("ons.mid2024.population_by_age", "ons.mid.population_by_age"),
    ],
)
def test__given_a_vintage_year_glued_to_a_word__then_the_record_set_id_normalizes(
    record_set_id: str, expected: str
) -> None:
    from microcosm.build.ledger_targets import _normalized_record_set_id

    assert _normalized_record_set_id(record_set_id) == expected


def test__given_one_series_published_per_vintage__then_latest_not_after_resolves() -> (
    None
):
    facts = []
    for year in (2023, 2024, 2025):
        fact = _consumer_fact_row_for_period(year, value=490_000 + year)
        fact["period"] = {"type": "month", "value": f"{year}-09"}
        fact["layout"] = {
            **fact["layout"],
            "record_set_id": f"scotgov.ctaxbase{year}.chargeable_dwellings.scotland",
        }
        facts.append(fact)
    reference = LedgerTargetReference(
        name="scotgov.council_tax_stock.band_a",
        ledger_selector={"source_name": "irs_soi"},
        entity="household",
        measure="council_tax/band_a",
        period=2025,
    )

    registry = compile_ledger_target_references(facts, [reference], country="uk")

    assert registry.specs[0].value == 490_000 + 2025


def test__given_an_aliased_row__then_hierarchy_keeps_the_roster_code_and_the_name() -> (
    None
):
    seed = _exact_agi_reference().hierarchy
    assert seed is not None
    fact = _linear_combination_fact(
        key="l7-barnsley",
        value=62_000,
        measure_id="line_07",
        band="A",
        geography_id="E08000038",
        geography_level="local_authority",
    )
    fact["geography"]["name"] = "Barnsley"
    fact["label"] = "Barnsley band A line 7"
    fact["layout"] = {
        **fact["layout"],
        "groupby_dimension": "geography",
        "groupby_dimension_label": "Geography",
        "groupby_value_id": "e08000038",
        "groupby_value_label": "Barnsley",
    }
    fact["dimension_labels"] = {
        "council_tax_band": "Council tax band",
        "geography": "Geography",
    }
    fact["dimension_value_labels"] = {
        "council_tax_band": {"A": "Band A"},
        "geography": {"e08000038": "Barnsley"},
    }
    reference = LedgerTargetReference(
        name="mhclg.council_tax_stock.by_area.band_a@E08000016",
        ledger_selector={
            "source_name": "irs_soi",
            "geography_level": "local_authority",
            "geography_id": ["E08000016", "E08000038"],
        },
        entity="household",
        measure="council_tax/band_a",
        period=2025,
        metadata={
            "geography_level": "local_authority",
            "geography_id": "E08000016",
            "geography_id_aliases": "E08000038",
        },
        hierarchy=CalibrationHierarchySeed(
            seed.provider, seed.category, target_label="Band A occupied dwellings"
        ),
    )

    registry = compile_ledger_target_references([fact], [reference], country="uk")

    spec = registry.specs[0]
    assert spec.value == 62_000
    assert spec.hierarchy is not None
    assert spec.hierarchy.geography.id == "E08000016"
    assert spec.hierarchy.geography.label == "Barnsley"
    assert spec.metadata["ledger_geography_id"] == "E08000038"


def test__given_numeric_universe_constraints__then_band_edges_are_stamped_as_filters() -> (
    None
):
    # HMRC's CGT size-of-gain and age tables publish a band as a categorical
    # dimension plus explicit numeric constraints; the edges must reach the
    # ``ledger_filter_*_lower_bound`` vocabulary the band materialization reads.
    fact = _consumer_fact_row_for_period(2024, value=73_000)
    fact["dimensions"] = {"cgt_gain_band": "gain_3000_to_5999"}
    fact["universe_constraints"] = {
        "domain": "capital_gains_tax",
        "constraints": [
            {"operator": "<", "role": "filter", "value": 6000, "variable": "cgt_gain"},
            {
                "operator": "==",
                "role": "filter",
                "value": "gain_3000_to_5999",
                "variable": "cgt_gain_band",
            },
            {"operator": ">=", "role": "filter", "value": 3000, "variable": "cgt_gain"},
        ],
    }
    reference = LedgerTargetReference(
        name="cgt gains band 3000",
        ledger_selector={"source_name": "irs_soi"},
        entity="person",
        measure="person_count",
        period=2024,
    )

    registry = compile_ledger_target_references([fact], [reference], country="uk")

    metadata = registry.specs[0].metadata
    assert metadata["ledger_filter_cgt_gain_band"] == "gain_3000_to_5999"
    assert metadata["ledger_filter_cgt_gain_lower_bound"] == "3000"
    assert metadata["ledger_filter_cgt_gain_upper_bound"] == "6000"
    assert "ledger_filter_cgt_gain_band_lower_bound" not in metadata


def test__given_bound_already_a_dimension__then_constraint_does_not_restamp_it() -> (
    None
):
    fact = _consumer_fact_row_for_period(2024, value=10.0)
    fact["dimensions"] = {"total_income_lower_bound": 12570}
    fact["universe_constraints"] = {
        "domain": "personal_incomes",
        "constraints": [
            {
                "operator": "==",
                "role": "filter",
                "value": 12570,
                "variable": "total_income_lower_bound",
            },
            {
                "operator": ">=",
                "role": "filter",
                "value": 12570,
                "variable": "total_income",
            },
            {"operator": ">", "role": "filter", "value": "n/a", "variable": "ignored"},
        ],
    }
    reference = LedgerTargetReference(
        name="spi band",
        ledger_selector={"source_name": "irs_soi"},
        entity="person",
        measure="person_count",
        period=2024,
    )

    registry = compile_ledger_target_references([fact], [reference], country="uk")

    metadata = registry.specs[0].metadata
    assert metadata["ledger_filter_total_income_lower_bound"] == "12570"
    # A constraint on a different variable adds its own edge; a non-numeric
    # constraint adds nothing.
    assert metadata["ledger_filter_total_income_lower_bound"] == "12570"
    assert "ledger_filter_ignored_lower_bound_exclusive" not in metadata


def test__given_dimension_named_for_a_bound_key__then_it_is_reported_as_shadowing() -> (
    None
):
    # The dimension stamp runs first and the constraint edges only through
    # ``setdefault``, so a dimension named for a bound key is what that key
    # carries, with no operator; the helper names every dimension that can
    # do that, or that makes the stamp skip the variable's rows outright.
    fact = _consumer_fact_row_for_period(2024, value=10.0)
    fact["dimensions"] = {"age_upper_bound": 10, "region": "north"}
    fact["universe_constraints"] = {
        "domain": "resident_population",
        "constraints": [
            {"operator": ">=", "role": "filter", "value": 5, "variable": "age"},
            {"operator": "<", "role": "filter", "value": 9, "variable": "age"},
        ],
    }
    reference = LedgerTargetReference(
        name="age band",
        ledger_selector={"source_name": "irs_soi"},
        entity="person",
        measure="person_count",
        period=2024,
    )

    metadata = (
        compile_ledger_target_references([fact], [reference], country="us")
        .specs[0]
        .metadata
    )
    # The ``< 9`` row lost its key to the dimension's operator-less value.
    assert metadata["ledger_filter_age_upper_bound"] == "10"
    assert metadata["ledger_filter_age_lower_bound"] == "5"
    assert constraint_bound_shadowing_dimensions(fact, "age") == ("age_upper_bound",)

    fact["dimensions"] = {"region": "north"}
    assert constraint_bound_shadowing_dimensions(fact, "age") == ()

    # Presence of the key is what counts, whatever its value: an ``age``
    # dimension valued ``None`` stamps nothing yet still skips every age row.
    fact["dimensions"] = {
        "age": None,
        "age_lower_bound": 5,
        "age_upper_bound_inclusive": 9,
    }
    assert constraint_bound_shadowing_dimensions(fact, "age") == (
        "age",
        "age_lower_bound",
        "age_upper_bound_inclusive",
    )

    # ``filters`` is read in place of ``dimensions``, as the stamp reads it.
    fact["filters"] = {"age_lower_bound": 5}
    assert constraint_bound_shadowing_dimensions(fact, "age") == ("age_lower_bound",)


def _ratio_fact(
    *,
    key: str,
    measure_id: str,
    value: float,
    level: str,
    geography_id: str,
    period: int = 2024,
) -> dict:
    fact = _consumer_fact_row_for_period(period, value=value)
    fact["aggregate_fact_key"] = f"ledger.aggregate_fact.v2:{key}"
    fact["semantic_fact_key"] = f"ledger.semantic_fact.v2:{key}"
    fact["layout"]["measure_id"] = measure_id
    fact["geography"] = {
        "level": level,
        "id": geography_id,
        "name": geography_id,
        "vintage": "current",
    }
    return fact


def _ratio_facts(
    *, base: float = 113_000, numerator: float = 551_000, denominator: float = 584_000
) -> list[dict]:
    return [
        _ratio_fact(
            key="london-total",
            measure_id="taxpayers_total",
            value=base,
            level="region",
            geography_id="E12000007",
        ),
        _ratio_fact(
            key="uk-individuals",
            measure_id="individuals_count",
            value=numerator,
            level="country",
            geography_id="K02000001",
        ),
        _ratio_fact(
            key="uk-total",
            measure_id="total_taxpayers",
            value=denominator,
            level="country",
            geography_id="K02000001",
        ),
    ]


def _ratio_reference(**overrides) -> LedgerTargetReference:
    values = {
        "name": "cgt taxpayers by region, London",
        "ledger_selector": {
            "source_name": "irs_soi",
            "source_measure_id": "taxpayers_total",
            "geography_level": "region",
            "geography_id": "E12000007",
            "period_type": "tax_year",
            "period_value": 2024,
        },
        "value_operation": "scaled_by_ratio",
        "value_operands": (
            {"role": "base"},
            {
                "role": "numerator",
                "source_measure_id": "individuals_count",
                "geography_level": "country",
                "geography_id": "K02000001",
            },
            {
                "role": "denominator",
                "source_measure_id": "total_taxpayers",
                "geography_level": "country",
                "geography_id": "K02000001",
            },
        ),
        "entity": "person",
        "measure": "hmrc/cgt_taxpayers_by_region@E12000007",
        "period": 2025,
    }
    values.update(overrides)
    return LedgerTargetReference(**values)


def test__given_scaled_by_ratio_reference__then_cell_is_translated_by_the_quotient() -> (
    None
):
    # HMRC Table 5 publishes CGT taxpayers by region including trusts while
    # the national target is individuals; the cell is restated on the
    # individuals basis by the Table 1 individuals/total share, and every
    # input is recorded rather than folded into a hand-typed factor.
    facts = _ratio_facts()
    reference = _ratio_reference()

    registry = compile_ledger_target_references(facts, [reference], country="uk")

    spec = registry.specs[0]
    assert spec.value == pytest.approx(113_000 * 551_000 / 584_000)
    metadata = spec.metadata
    assert metadata["ledger_value_formula"] == "base * numerator / denominator"
    assert metadata["ledger_value_base"] == "113000.0"
    assert metadata["ledger_value_numerator"] == "551000.0"
    assert metadata["ledger_value_denominator"] == "584000.0"
    assert metadata["ledger_value_ratio"] == repr(551_000 / 584_000)
    # The cell keeps its own identity: the national operands translate it,
    # they do not relocate it.
    assert metadata["ledger_geography_level"] == "region"
    assert metadata["ledger_geography_id"] == "E12000007"
    assert metadata["ledger_aggregate_fact_key"] == (
        "ledger.aggregate_fact.v2:london-total"
    )
    assert json.loads(metadata["ledger_member_fact_keys"]) == [
        "ledger.aggregate_fact.v2:london-total",
        "ledger.aggregate_fact.v2:uk-individuals",
        "ledger.aggregate_fact.v2:uk-total",
    ]


def test__given_scaled_by_ratio_reference__then_operand_selectors_inherit_pins() -> (
    None
):
    selectors = reference_fact_selectors(_ratio_reference())

    assert len(selectors) == 3
    assert selectors[0] == _ratio_reference().ledger_selector
    assert selectors[1] == {
        "source_name": "irs_soi",
        "period_type": "tax_year",
        "period_value": 2024,
        "source_measure_id": "individuals_count",
        "geography_level": "country",
        "geography_id": "K02000001",
    }
    assert selectors[2]["source_measure_id"] == "total_taxpayers"
    # A plain reference exposes only its own selector.
    assert len(reference_fact_selectors(_exact_agi_reference())) == 1


@pytest.mark.parametrize(
    ("numerator", "denominator", "message"),
    [
        (584_000, 551_000, r"must lie in \(0, 1\]"),
        (0, 584_000, r"must lie in \(0, 1\]"),
        (551_000, 0, "finite positive"),
    ],
)
def test__given_ratio_outside_a_subset_share__then_scaled_by_ratio_refuses(
    numerator: float, denominator: float, message: str
) -> None:
    facts = _ratio_facts(numerator=numerator, denominator=denominator)
    with pytest.raises(ValueError, match=message):
        compile_ledger_target_references(facts, [_ratio_reference()], country="uk")


def test__given_explicit_max_ratio__then_scaled_by_ratio_reconciles_within_bound() -> (
    None
):
    facts = _ratio_facts(numerator=560_000, denominator=550_000)
    operands = (
        {"role": "base", "max_ratio": 1.05},
        *_ratio_reference().value_operands[1:],
    )
    reg = compile_ledger_target_references(
        facts, [_ratio_reference(value_operands=operands)], country="uk"
    )
    spec = reg.specs[0]
    assert spec.value == pytest.approx(113_000 * (560_000 / 550_000))
    assert spec.metadata["ledger_value_max_ratio"] == repr(1.05)

    # Exceeding the declared max_ratio still refuses.
    too_large = _ratio_facts(numerator=600_000, denominator=550_000)
    with pytest.raises(ValueError, match=r"must lie in \(0, 1\.05\]"):
        compile_ledger_target_references(
            too_large, [_ratio_reference(value_operands=operands)], country="uk"
        )


@pytest.mark.parametrize("bad_max", [1.0, 0.5, 2.5, True, "1.05"])
def test__given_invalid_max_ratio__then_scaled_by_ratio_refuses(bad_max) -> None:
    operands = (
        {"role": "base", "max_ratio": bad_max},
        *_ratio_reference().value_operands[1:],
    )
    with pytest.raises(ValueError, match="max_ratio must be a finite number"):
        _ratio_reference(value_operands=operands)


def test__given_operand_without_a_fact__then_scaled_by_ratio_refuses() -> None:
    facts = _ratio_facts()[:2]
    with pytest.raises(ValueError, match="'denominator' did not resolve exactly once"):
        compile_ledger_target_references(facts, [_ratio_reference()], country="uk")


def test__given_operands_at_another_period__then_scaled_by_ratio_refuses() -> None:
    facts = _ratio_facts()
    facts[2] = _ratio_fact(
        key="uk-total-2023",
        measure_id="total_taxpayers",
        value=560_000,
        level="country",
        geography_id="K02000001",
        period=2023,
    )
    selector = {
        key: value
        for key, value in _ratio_reference().ledger_selector.items()
        if key not in {"period_type", "period_value"}
    }
    reference = _ratio_reference(ledger_selector=selector)
    with pytest.raises(ValueError, match="same period as the base cell"):
        compile_ledger_target_references(facts, [reference], country="uk")


@pytest.mark.parametrize(
    ("operands", "message"),
    [
        (
            ({"role": "numerator"}, {"role": "denominator"}),
            "exactly ordered base/numerator/denominator",
        ),
        (
            (
                {"role": "base", "geography_id": "E12000001"},
                {"role": "numerator", "source_measure_id": "a"},
                {"role": "denominator", "source_measure_id": "b"},
            ),
            "takes no overrides",
        ),
        (
            (
                {"role": "base"},
                {"role": "numerator"},
                {"role": "denominator", "source_measure_id": "b"},
            ),
            "needs at least one selector field",
        ),
    ],
)
def test__given_malformed_scaled_by_ratio_operands__then_reference_refuses(
    operands: tuple, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ratio_reference(value_operands=operands)


def test__given_pinned_period_summed_numerator_scaled_by_ratio__then_cross_publisher_ratio_resolves() -> (
    None
):
    base = _ratio_fact(
        key="treasury-nzs-fy2026",
        measure_id="published_expenses_nzd",
        value=26_481_340_000,
        level="country",
        geography_id="NZ",
        period=2026,
    )
    base["period"] = {"type": "fiscal_year", "value": 2026}
    base["source"] = {**base["source"], "source_name": "treasury"}
    base["observed_measure"] = {
        **base["observed_measure"],
        "source_name": "treasury",
        "source_measure_id": "published_expenses_nzd",
    }
    base["entity"] = {**base["entity"], "name": "government"}
    base["dimensions"] = {}
    ta1 = _ratio_fact(
        key="msd-nzs-ta1",
        measure_id="nzs_recipients",
        value=500_000,
        level="local_authority",
        geography_id="nz-ta-001",
        period=2026,
    )
    ta2 = _ratio_fact(
        key="msd-nzs-ta2",
        measure_id="nzs_recipients",
        value=400_000,
        level="local_authority",
        geography_id="nz-ta-002",
        period=2026,
    )
    nat = _ratio_fact(
        key="msd-nzs-nat",
        measure_id="nzs_recipients",
        value=1_000_000,
        level="country",
        geography_id="NZ",
        period=2026,
    )
    for row in (ta1, ta2, nat):
        row["period"] = {"type": "month", "value": "2026-06"}
        row["source"] = {**row["source"], "source_name": "msd"}
        row["observed_measure"] = {
            **row["observed_measure"],
            "source_name": "msd",
            "source_measure_id": "nzs_recipients",
        }
        row["entity"] = {**row["entity"], "name": "person"}
        row["dimensions"] = {}
    ref = LedgerTargetReference(
        name="treasury_nz_super_expenditure",
        ledger_selector={
            "source_name": "treasury",
            "source_measure_id": "published_expenses_nzd",
            "entity_name": "government",
            "period_type": "fiscal_year",
            "period_value": 2026,
            "geography_level": "country",
            "geography_id": "NZ",
            "aggregate_fact_key": base["aggregate_fact_key"],
        },
        value_operation="scaled_by_ratio",
        value_operands=(
            {"role": "base"},
            {
                "role": "numerator",
                "expected_member_count": 2,
                "source_name": "msd",
                "source_measure_id": "nzs_recipients",
                "entity_name": "person",
                "period_type": "month",
                "period_value": "2026-06",
                "geography_level": "local_authority",
                "geography_id": ["nz-ta-001", "nz-ta-002"],
                "aggregate_fact_key": [
                    ta1["aggregate_fact_key"],
                    ta2["aggregate_fact_key"],
                ],
            },
            {
                "role": "denominator",
                "source_name": "msd",
                "source_measure_id": "nzs_recipients",
                "entity_name": "person",
                "period_type": "month",
                "period_value": "2026-06",
                "geography_level": "country",
                "geography_id": "NZ",
                "aggregate_fact_key": nat["aggregate_fact_key"],
            },
        ),
        entity="person",
        measure="nz_super_annual_gross_transfer_nzd",
        period=2026,
        family="benefit_expenditure",
    )
    registry = compile_ledger_target_references(
        [base, ta1, ta2, nat], [ref], country="nz"
    )
    assert len(registry.specs) == 1
    assert registry.specs[0].value == pytest.approx(26_481_340_000 * 0.9)
    # Wrong expected_member_count must refuse.
    bad_ops = (
        ref.value_operands[0],
        {**ref.value_operands[1], "expected_member_count": 3},
        ref.value_operands[2],
    )
    bad_ref = replace(ref, value_operands=bad_ops)
    with pytest.raises(ValueError, match="expected 3 facts, got 2"):
        compile_ledger_target_references([base, ta1, ta2, nat], [bad_ref], country="nz")
    # Duplicate TA (two facts for nz-ta-002, zero for nz-ta-001) must refuse.
    ta2_dup = {**ta2, "aggregate_fact_key": "ledger.aggregate_fact.v2:msd-nzs-ta2-dup"}
    dup_ops = (
        ref.value_operands[0],
        {
            **ref.value_operands[1],
            "aggregate_fact_key": [
                ta2["aggregate_fact_key"],
                ta2_dup["aggregate_fact_key"],
            ],
        },
        ref.value_operands[2],
    )
    dup_ref = replace(ref, value_operands=dup_ops)
    with pytest.raises(ValueError, match="matched 0 facts"):
        compile_ledger_target_references(
            [base, ta2, ta2_dup, nat], [dup_ref], country="nz"
        )
    # Mismatched pinned ratio periods must refuse at construction.
    mismatch_ops = (
        ref.value_operands[0],
        ref.value_operands[1],
        {**ref.value_operands[2], "period_value": "2026-05"},
    )
    with pytest.raises(ValueError, match="must pin the same period"):
        replace(ref, value_operands=mismatch_ops)
    # Half-pinned ratio period (only numerator pins 2026-06, denominator inherits FY2026)
    # must refuse at compilation because operands do not resolve at the base cell's period.
    half_ops = (
        ref.value_operands[0],
        ref.value_operands[1],
        {
            k: v
            for k, v in ref.value_operands[2].items()
            if k not in {"period_type", "period_value"}
        },
    )
    half_ref = replace(ref, value_operands=half_ops)
    with pytest.raises(ValueError, match="did not resolve exactly once|same period"):
        compile_ledger_target_references(
            [base, ta1, ta2, nat], [half_ref], country="nz"
        )
    # Direct target_spec_from_ledger_reference call with wrong fact count must refuse.
    with pytest.raises(ValueError, match="requires 4 facts"):
        target_spec_from_ledger_reference((base, ta1, nat), ref, country="nz")


def _cy_window_fact(
    *,
    key: str,
    value: float,
    opening_year: int,
    measure_id: str = "total_tax_amount",
    assertion: str = "source_projection",
    period_type: str = "tax_year",
):
    fact = _consumer_fact_row_for_period(opening_year, value=value)
    fact["aggregate_fact_key"] = f"ledger.aggregate_fact.v2:{key}"
    fact["semantic_fact_key"] = f"ledger.semantic_fact.v2:{key}"
    fact["legacy_fact_key"] = f"ledger.fact.v1:{key}"
    fact["period"] = {"type": period_type, "value": opening_year}
    fact["assertion"] = assertion
    fact["layout"] = {**fact["layout"], "measure_id": measure_id}
    fact["observed_measure"] = {
        **fact.get("observed_measure", {}),
        "source_measure_id": measure_id,
    }
    return fact


def _cy_window_reference(**overrides) -> LedgerTargetReference:
    values = {
        "name": "income tax liabilities, calendar 2025",
        "ledger_selector": {
            "source_name": "irs_soi",
            "source_measure_id": "total_tax_amount",
            "geography_level": "country",
            "geography_id": "0100000US",
        },
        "value_operation": "calendar_year_window",
        "assertion_policy": "allow_source_projection",
        "entity": "person",
        "measure": "hmrc/income_tax_liabilities",
        "family": "hmrc_spi",
        "period": 2025,
    }
    values.update(overrides)
    return LedgerTargetReference(**values)


def test__given_the_two_overlapping_years__then_calendar_year_window_weights_them_by_months() -> (
    None
):
    facts = [
        _cy_window_fact(
            key="fy2023", value=274.0, opening_year=2023, assertion="observation"
        ),
        _cy_window_fact(key="fy2024", value=304.0, opening_year=2024),
        _cy_window_fact(key="fy2025", value=329.0, opening_year=2025),
        _cy_window_fact(key="fy2026", value=347.0, opening_year=2026),
    ]
    registry = compile_ledger_target_references(
        facts, [_cy_window_reference()], country="uk"
    )

    spec = registry.specs[0]
    assert spec.value == pytest.approx(0.25 * 304.0 + 0.75 * 329.0)
    assert spec.period == 2025
    assert spec.metadata["ledger_value_operation"] == "calendar_year_window"
    assert spec.metadata["ledger_value_formula"] == (
        "3/12 * FY2024 + 9/12 * FY2025 (the months to the end of calendar year 2025)"
    )
    assert spec.metadata["ledger_calendar_year_window_target_year"] == "2025"
    members = json.loads(spec.metadata["ledger_calendar_year_window_members"])
    assert set(members) == {"2024", "2025"}
    assert members["2024"]["weight"] == "0.25"
    assert members["2025"]["fact_key"] == "ledger.aggregate_fact.v2:fy2025"
    assert json.loads(spec.metadata["ledger_member_fact_keys"]) == [
        "ledger.aggregate_fact.v2:fy2024",
        "ledger.aggregate_fact.v2:fy2025",
    ]
    assert spec.metadata["ledger_resolved_assertion"] == "source_projection"


def test__given_a_two_series_selector__then_calendar_year_window_sums_the_windowed_series() -> (
    None
):
    # Given: a total declared as two series (the welfare-cap cells of one
    # expenditure line), each with both years of the window.
    facts = [
        _cy_window_fact(
            key="in_cap_fy2024", value=100.0, opening_year=2024, measure_id="in_cap"
        ),
        _cy_window_fact(
            key="in_cap_fy2025", value=120.0, opening_year=2025, measure_id="in_cap"
        ),
        _cy_window_fact(
            key="out_fy2024", value=300.0, opening_year=2024, measure_id="outside_cap"
        ),
        _cy_window_fact(
            key="out_fy2025", value=340.0, opening_year=2025, measure_id="outside_cap"
        ),
    ]
    reference = _cy_window_reference(
        name="universal credit, calendar 2025",
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": ["in_cap", "outside_cap"],
            "geography_level": "country",
            "geography_id": "0100000US",
        },
    )
    registry = compile_ledger_target_references(facts, [reference], country="uk")

    spec = registry.specs[0]
    assert spec.value == pytest.approx(0.25 * (100.0 + 300.0) + 0.75 * (120.0 + 340.0))
    assert spec.metadata["ledger_calendar_year_window_series"] == "2"
    assert spec.metadata["ledger_value_formula"].startswith(
        "sum over 2 series of [3/12 * FY2024"
    )
    members = json.loads(spec.metadata["ledger_calendar_year_window_members"])
    assert set(members) == {
        "in_cap@2024",
        "in_cap@2025",
        "outside_cap@2024",
        "outside_cap@2025",
    }
    assert members["outside_cap@2025"]["weight"] == "0.75"


def test__given_several_pinned_dimension_values__then_calendar_year_window_sums_each() -> (
    None
):
    # Given: one measure published per service (DfI's Translink receipts), the
    # selector pinning two services, each with both years of the window.
    facts = []
    for service, values in (
        ("ulsterbus", (38.0, 38.4)),
        ("metro_glider", (49.6, 49.0)),
    ):
        for opening_year, value in zip((2024, 2025), values, strict=True):
            fact = _cy_window_fact(
                key=f"{service}_fy{opening_year}",
                value=value,
                opening_year=opening_year,
                measure_id="passenger_receipts",
            )
            fact["dimensions"] = {**fact["dimensions"], "service": service}
            facts.append(fact)
    reference = _cy_window_reference(
        name="bus passenger receipts, calendar 2025",
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "passenger_receipts",
            "geography_level": "country",
            "geography_id": "0100000US",
            "dimension_values": {"service": ["ulsterbus", "metro_glider"]},
        },
    )
    registry = compile_ledger_target_references(facts, [reference], country="uk")

    spec = registry.specs[0]
    assert spec.value == pytest.approx(0.25 * (38.0 + 49.6) + 0.75 * (38.4 + 49.0))
    assert spec.metadata["ledger_calendar_year_window_series"] == "2"
    members = json.loads(spec.metadata["ledger_calendar_year_window_members"])
    assert set(members) == {
        "passenger_receipts[service=metro_glider]@2024",
        "passenger_receipts[service=metro_glider]@2025",
        "passenger_receipts[service=ulsterbus]@2024",
        "passenger_receipts[service=ulsterbus]@2025",
    }


def test__given_a_pinned_dimension_value_short_of_a_year__then_calendar_year_window_refuses() -> (
    None
):
    facts = []
    for service, years in (("ulsterbus", (2024, 2025)), ("metro_glider", (2025,))):
        for opening_year in years:
            fact = _cy_window_fact(
                key=f"{service}_fy{opening_year}",
                value=10.0,
                opening_year=opening_year,
                measure_id="passenger_receipts",
            )
            fact["dimensions"] = {**fact["dimensions"], "service": service}
            facts.append(fact)
    reference = _cy_window_reference(
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "passenger_receipts",
            "geography_level": "country",
            "geography_id": "0100000US",
            "dimension_values": {"service": ["ulsterbus", "metro_glider"]},
        },
    )

    with pytest.raises(ValueError, match="1 of 2 matched series carry both"):
        compile_ledger_target_references(facts, [reference], country="uk")


def test__given_a_pinned_dimension_value_with_no_facts__then_calendar_year_window_refuses() -> (
    None
):
    # Given: both years for one pinned service and no fact at all for the other.
    facts = []
    for opening_year in (2024, 2025):
        fact = _cy_window_fact(
            key=f"ulsterbus_fy{opening_year}",
            value=10.0,
            opening_year=opening_year,
            measure_id="passenger_receipts",
        )
        fact["dimensions"] = {**fact["dimensions"], "service": "ulsterbus"}
        facts.append(fact)
    reference = _cy_window_reference(
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "passenger_receipts",
            "geography_level": "country",
            "geography_id": "0100000US",
            "dimension_values": {"service": ["ulsterbus", "metro_glider"]},
        },
    )

    with pytest.raises(ValueError, match="each of 2 series .* 1 of 1 matched series"):
        compile_ledger_target_references(facts, [reference], country="uk")


def test__given_two_series_of_one_pinned_value_and_none_of_the_other__then_calendar_year_window_refuses() -> (
    None
):
    # Given: two ulsterbus series that differ only in their record set, both
    # complete, and no metro_glider fact: two complete series, but not one per
    # pinned service (the review of microcosm#1422).
    facts = []
    for record_set in ("a", "b"):
        for opening_year in (2024, 2025):
            fact = _cy_window_fact(
                key=f"ulsterbus_{record_set}_fy{opening_year}",
                value=10.0,
                opening_year=opening_year,
                measure_id="passenger_receipts",
            )
            fact["dimensions"] = {**fact["dimensions"], "service": "ulsterbus"}
            fact["layout"] = {**fact["layout"], "record_set_id": f"set_{record_set}"}
            facts.append(fact)
    reference = _cy_window_reference(
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "passenger_receipts",
            "geography_level": "country",
            "geography_id": "0100000US",
            "dimension_values": {"service": ["ulsterbus", "metro_glider"]},
        },
    )

    with pytest.raises(ValueError, match="one series per declared selector member"):
        compile_ledger_target_references(facts, [reference], country="uk")


def test__given_a_two_series_selector_short_of_a_year__then_calendar_year_window_refuses() -> (
    None
):
    facts = [
        _cy_window_fact(
            key="in_cap_fy2024", value=100.0, opening_year=2024, measure_id="in_cap"
        ),
        _cy_window_fact(
            key="in_cap_fy2025", value=120.0, opening_year=2025, measure_id="in_cap"
        ),
        _cy_window_fact(
            key="out_fy2025", value=340.0, opening_year=2025, measure_id="outside_cap"
        ),
    ]
    reference = _cy_window_reference(
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": ["in_cap", "outside_cap"],
            "geography_level": "country",
            "geography_id": "0100000US",
        },
    )

    with pytest.raises(ValueError, match="1 of 2 matched series carry both"):
        compile_ledger_target_references(facts, [reference], country="uk")


def test__given_a_year_missing__then_calendar_year_window_refuses() -> None:
    facts = [_cy_window_fact(key="fy2025", value=329.0, opening_year=2025)]

    with pytest.raises(ValueError, match="needs the years opening in \\[2024, 2025\\]"):
        compile_ledger_target_references(facts, [_cy_window_reference()], country="uk")


def test__given_projections_without_the_policy__then_calendar_year_window_finds_no_year() -> (
    None
):
    facts = [
        _cy_window_fact(key="fy2024", value=304.0, opening_year=2024),
        _cy_window_fact(key="fy2025", value=329.0, opening_year=2025),
    ]

    with pytest.raises(ValueError):
        compile_ledger_target_references(
            facts,
            [_cy_window_reference(assertion_policy="observed_only")],
            country="uk",
        )


def test__given_monthly_facts__then_calendar_year_window_refuses_the_period_type() -> (
    None
):
    facts = [
        _cy_window_fact(key="m1", value=1.0, opening_year=2024, period_type="month"),
        _cy_window_fact(key="m2", value=1.0, opening_year=2025, period_type="month"),
    ]
    for fact in facts:
        fact["period"] = {"type": "month", "value": f"{fact['period']['value']}-06"}

    with pytest.raises(ValueError, match="composes fiscal- or tax-year facts"):
        compile_ledger_target_references(facts, [_cy_window_reference()], country="uk")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"value_operands": ({"weight": 1},)}, "takes no value_operands"),
        ({"period_match_policy": "exact"}, "latest_not_after"),
        ({"period": None}, "explicit calendar-year target period"),
    ],
)
def test__given_a_malformed_window_reference__then_it_is_refused(
    overrides, message
) -> None:
    with pytest.raises(ValueError, match=message):
        _cy_window_reference(**overrides)


def _per_year_measure_facts():
    # DWP's benefit expenditure tables give each fiscal year its own measure.
    return [
        _cy_window_fact(
            key=f"{measure}_{year}",
            value=value,
            opening_year=year,
            measure_id=f"{measure}_{year}",
            assertion="observation" if year < 2025 else "source_projection",
            period_type="fiscal_year",
        )
        for measure, values in (
            ("expenditure", {2023: 6.25, 2024: 6.85, 2025: 7.11, 2026: 7.27}),
            ("caseload", {2024: 1.104, 2025: 1.109}),
        )
        for year, value in values.items()
    ]


_PER_YEAR_MEASURE_SELECTOR = {
    "source_name": "irs_soi",
    "geography_level": "country",
    "geography_id": "0100000US",
    "source_measure_id_by_opening_year": {
        "2024": "expenditure_2024",
        "2025": "expenditure_2025",
    },
}


def test__given_a_year_to_measure_map__then_calendar_year_window_reads_one_series() -> (
    None
):
    registry = compile_ledger_target_references(
        _per_year_measure_facts(),
        [_cy_window_reference(ledger_selector=_PER_YEAR_MEASURE_SELECTOR)],
        country="uk",
    )

    spec = registry.specs[0]
    assert spec.value == pytest.approx(0.25 * 6.85 + 0.75 * 7.11)
    assert spec.metadata["ledger_calendar_year_window_series"] == "1"
    assert spec.metadata["ledger_value_formula"] == (
        "3/12 * FY2024 + 9/12 * FY2025 (the months to the end of calendar year 2025)"
    )
    members = json.loads(spec.metadata["ledger_calendar_year_window_members"])
    assert {year: member["fact_key"] for year, member in members.items()} == {
        "2024": "ledger.aggregate_fact.v2:expenditure_2024",
        "2025": "ledger.aggregate_fact.v2:expenditure_2025",
    }
    assert spec.metadata["ledger_resolved_assertion"] == "source_projection"


def test__given_per_year_measures_without_the_map__then_calendar_year_window_refuses() -> (
    None
):
    # Each year's measure is its own series, so neither carries both years.
    selector = {
        key: value
        for key, value in _PER_YEAR_MEASURE_SELECTOR.items()
        if key != "source_measure_id_by_opening_year"
    }

    with pytest.raises(ValueError, match="from one series; found \\[2024, 2025\\]"):
        compile_ledger_target_references(
            _per_year_measure_facts(),
            [_cy_window_reference(ledger_selector=selector)],
            country="uk",
        )


def test__given_a_year_to_measure_map__then_a_fact_matches_only_its_own_year() -> None:
    facts = {
        (fact["layout"]["measure_id"], fact["period"]["value"]): fact
        for fact in _per_year_measure_facts()
    }
    # A measure stamped at another year matches no entry of the map.
    misdated = {
        **facts[("expenditure_2025", 2025)],
        "period": {
            "type": "fiscal_year",
            "value": 2024,
        },
    }

    assert selector_field_is_supported("source_measure_id_by_opening_year")
    assert fact_matches_selector(
        facts[("expenditure_2024", 2024)], _PER_YEAR_MEASURE_SELECTOR
    )
    assert fact_matches_selector(
        facts[("expenditure_2025", 2025)], _PER_YEAR_MEASURE_SELECTOR
    )
    assert not fact_matches_selector(misdated, _PER_YEAR_MEASURE_SELECTOR)
    assert not fact_matches_selector(
        facts[("expenditure_2026", 2026)], _PER_YEAR_MEASURE_SELECTOR
    )
    assert not fact_matches_selector(
        facts[("caseload_2025", 2025)], _PER_YEAR_MEASURE_SELECTOR
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"source_measure_id": "expenditure_2025"},
            "declares both 'source_measure_id'",
        ),
        (
            {
                "source_measure_id_by_opening_year": {
                    "FY2024": "expenditure_2024",
                    "2025": "expenditure_2025",
                }
            },
            "four-digit opening year",
        ),
        ({"source_measure_id_by_opening_year": {}}, "non-empty mapping"),
        ({"source_concept": ["a", "b"]}, "list-valued series key"),
    ],
)
def test__given_a_malformed_year_to_measure_map__then_the_window_refuses(
    overrides, message
) -> None:
    with pytest.raises(ValueError, match=message):
        _cy_window_reference(
            ledger_selector={**_PER_YEAR_MEASURE_SELECTOR, **overrides}
        )


def test__given_a_map_of_other_years__then_calendar_year_window_refuses_at_resolution() -> (
    None
):
    reference = _cy_window_reference(
        ledger_selector={
            **_PER_YEAR_MEASURE_SELECTOR,
            "source_measure_id_by_opening_year": {
                "2023": "expenditure_2023",
                "2024": "expenditure_2024",
            },
        }
    )

    with pytest.raises(ValueError, match="reads the years opening in \\[2024, 2025\\]"):
        compile_ledger_target_references(
            _per_year_measure_facts(), [reference], country="uk"
        )


def test__given_a_mapped_window_restamped_to_another_year__then_it_defers() -> None:
    # A compile restamps references to its own period (the 2023 parity
    # receipt); the map then names no year the window reads, so the row has
    # no fact at or before the period, the way any unpublished year defers.
    reference = replace(
        _cy_window_reference(ledger_selector=_PER_YEAR_MEASURE_SELECTOR), period=2023
    )

    with pytest.raises(ValueError, match="at or before target period"):
        compile_ledger_target_references(
            _per_year_measure_facts(), [reference], country="uk"
        )


def test__given_a_year_to_measure_map_outside_a_window__then_reference_refuses() -> (
    None
):
    with pytest.raises(
        ValueError, match="composes the years of a calendar_year_window"
    ):
        _cy_window_reference(
            ledger_selector=_PER_YEAR_MEASURE_SELECTOR, value_operation="identity"
        )


_EFO_EDITIONS = {
    "march": ("EFO March 2026 detailed forecast tables: receipts", "2026_03"),
    "october": ("EFO October 2026 detailed forecast tables: receipts", "2026_10"),
}


def _edition_fact(
    *,
    opening_year: int,
    value: float,
    edition: str,
    concept: str = "obr.income_tax",
    assertion: str = "observation",
) -> dict:
    # OBR's EFO since PolicyEngine/chronicle#397: each line and year keeps its
    # latest edition's number, so a window's two years sit in two tables.
    table, month = _EFO_EDITIONS[edition]
    line = concept.removeprefix("obr.")
    fact = _cy_window_fact(
        key=f"{line}_{edition}_fy{opening_year}",
        value=value,
        opening_year=opening_year,
        measure_id="amount",
        assertion=assertion,
        period_type="fiscal_year",
    )
    fact["source"] = {**fact["source"], "source_name": "obr", "source_table": table}
    fact["observed_measure"] = {
        **fact["observed_measure"],
        "source_name": "obr",
        "source_table": table,
        "source_concept": concept,
    }
    fact["layout"] = {
        **fact["layout"],
        "record_set_id": f"obr.efo_{month}.receipts.{line}.fy{opening_year}",
        "groupby_value_id": line,
    }
    return fact


def _two_edition_facts() -> list[dict]:
    return [
        _edition_fact(opening_year=2024, value=305.9, edition="march"),
        _edition_fact(opening_year=2025, value=329.3, edition="october"),
        _edition_fact(
            opening_year=2026,
            value=365.4,
            edition="october",
            assertion="source_projection",
        ),
    ]


_TWO_EDITION_SELECTOR = {
    "source_name": "obr",
    "source_concept": "obr.income_tax",
    "geography_level": "country",
    "geography_id": "0100000US",
    "source_table_by_opening_year": {
        "2024": _EFO_EDITIONS["march"][0],
        "2025": _EFO_EDITIONS["october"][0],
    },
}


def test__given_a_year_to_table_map__then_calendar_year_window_reads_two_editions_as_one_series() -> (
    None
):
    # A stale March projection of FY2025-26 matches no entry of the map.
    facts = [
        *_two_edition_facts(),
        _edition_fact(
            opening_year=2025,
            value=327.0,
            edition="march",
            assertion="source_projection",
        ),
    ]
    registry = compile_ledger_target_references(
        facts,
        [_cy_window_reference(ledger_selector=_TWO_EDITION_SELECTOR)],
        country="uk",
    )

    spec = registry.specs[0]
    assert spec.value == pytest.approx(0.25 * 305.9 + 0.75 * 329.3)
    assert spec.metadata["ledger_calendar_year_window_series"] == "1"
    members = json.loads(spec.metadata["ledger_calendar_year_window_members"])
    assert {year: member["fact_key"] for year, member in members.items()} == {
        "2024": "ledger.aggregate_fact.v2:income_tax_march_fy2024",
        "2025": "ledger.aggregate_fact.v2:income_tax_october_fy2025",
    }
    assert spec.metadata["ledger_resolved_assertion"] == "observation"


def test__given_two_editions_without_the_table_map__then_calendar_year_window_refuses() -> (
    None
):
    # Each edition's record set is its own series, so neither carries both years.
    selector = {
        key: value
        for key, value in _TWO_EDITION_SELECTOR.items()
        if key != "source_table_by_opening_year"
    }

    with pytest.raises(ValueError, match="from one series; found \\[2024, 2025\\]"):
        compile_ledger_target_references(
            _two_edition_facts(),
            [_cy_window_reference(ledger_selector=selector)],
            country="uk",
        )


def test__given_a_year_to_table_map__then_a_fact_matches_only_its_own_year() -> None:
    march_2024, october_2025, october_2026 = _two_edition_facts()
    march_2025 = _edition_fact(opening_year=2025, value=327.0, edition="march")

    assert selector_field_is_supported("source_table_by_opening_year")
    assert fact_matches_selector(march_2024, _TWO_EDITION_SELECTOR)
    assert fact_matches_selector(october_2025, _TWO_EDITION_SELECTOR)
    assert not fact_matches_selector(march_2025, _TWO_EDITION_SELECTOR)
    assert not fact_matches_selector(october_2026, _TWO_EDITION_SELECTOR)


def test__given_a_year_to_table_map_over_two_concepts__then_each_is_windowed_across_editions() -> (
    None
):
    # OBR's two universal credit cells, inside and outside the welfare cap.
    facts = [
        _edition_fact(opening_year=year, value=value, edition=edition, concept=concept)
        for concept, values in (
            ("obr.universal_credit_in_cap", (40.0, 45.0)),
            ("obr.universal_credit_outside_cap", (30.0, 33.0)),
        )
        for year, edition, value in zip(
            (2024, 2025), ("march", "october"), values, strict=True
        )
    ]
    reference = _cy_window_reference(
        ledger_selector={
            **_TWO_EDITION_SELECTOR,
            "source_concept": [
                "obr.universal_credit_in_cap",
                "obr.universal_credit_outside_cap",
            ],
        }
    )
    registry = compile_ledger_target_references(facts, [reference], country="uk")

    spec = registry.specs[0]
    assert spec.value == pytest.approx(0.25 * (40.0 + 30.0) + 0.75 * (45.0 + 33.0))
    assert spec.metadata["ledger_calendar_year_window_series"] == "2"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"source_table": _EFO_EDITIONS["october"][0]},
            "declares both 'source_table'",
        ),
        (
            {
                "source_table_by_opening_year": {
                    "FY2024": _EFO_EDITIONS["march"][0],
                    "2025": _EFO_EDITIONS["october"][0],
                }
            },
            "four-digit opening year",
        ),
        ({"source_table_by_opening_year": {}}, "non-empty mapping"),
        (
            {
                "source_measure_id_by_opening_year": {
                    "2024": "amount",
                    "2025": "amount",
                }
            },
            "by measure or by table, not both",
        ),
    ],
)
def test__given_a_malformed_year_to_table_map__then_the_window_refuses(
    overrides, message
) -> None:
    with pytest.raises(ValueError, match=message):
        _cy_window_reference(ledger_selector={**_TWO_EDITION_SELECTOR, **overrides})


def test__given_a_year_to_table_map_outside_a_window__then_reference_refuses() -> None:
    with pytest.raises(
        ValueError, match="composes the years of a calendar_year_window"
    ):
        _cy_window_reference(
            ledger_selector=_TWO_EDITION_SELECTOR, value_operation="identity"
        )


@pytest.mark.parametrize(
    ("value", "normalized"),
    [
        ("03_2025", ""),
        ("2025-12", ""),
        ("12_2025", ""),
        ("dec2024", ""),
        ("table_1_2", "table_1_2"),
        ("13_2025", "13"),
        ("london", "london"),
    ],
)
def test__given_a_numeric_month_beside_its_year__then_it_is_a_period(
    value: str, normalized: str
) -> None:
    # ONS's June 2026 public sector employment edition keys its quarter rows
    # 03_2025, 06_2025, ...: one series, so a monthly window can average them
    # (microcosm#1123).
    from microcosm.build.ledger_targets import _normalized_period_bearing_id

    assert _normalized_period_bearing_id(value) == normalized


def _rolled_facts(*, numerator: float = 3_175_181, base_cells: int = 1) -> list[dict]:
    facts = [
        _ratio_fact(
            key=f"wales-households-{index}",
            measure_id="households_total",
            value=1_388_543 / base_cells,
            level="country",
            geography_id="W92000004",
            period=2024,
        )
        for index in range(base_cells)
    ]
    return [
        *facts,
        _ratio_fact(
            key="wales-population-2025",
            measure_id="population",
            value=numerator,
            level="country",
            geography_id="W92000004",
            period=2025,
        ),
        _ratio_fact(
            key="wales-population-2024",
            measure_id="population",
            value=3_177_949,
            level="country",
            geography_id="W92000004",
            period=2024,
        ),
    ]


def _rolled_reference(**overrides) -> LedgerTargetReference:
    values = {
        "name": "households, Wales",
        "ledger_selector": {
            "source_name": "irs_soi",
            "source_measure_id": "households_total",
            "geography_id": "W92000004",
        },
        "value_operation": "rolled_forward_by_ratio",
        "value_operands": (
            {"role": "base"},
            {
                "role": "numerator",
                "source_measure_id": "population",
                "geography_id": "W92000004",
                "period_type": "tax_year",
                "period_value": 2025,
            },
            {
                "role": "denominator",
                "source_measure_id": "population",
                "geography_id": "W92000004",
                "period_type": "tax_year",
                "period_value": 2024,
            },
        ),
        "entity": "household",
        "measure": "households@W92000004",
        "period": 2025,
    }
    values.update(overrides)
    return LedgerTargetReference(**values)


def test__given_rolled_forward_reference__then_the_base_grows_by_the_pinned_ratio():
    # microcosm#1123: Wales's official mid-2024 household estimate carried to
    # 2025 by its mid-2025/mid-2024 population; the ratio may exceed one
    # (unlike scaled_by_ratio) and every input is recorded.
    registry = compile_ledger_target_references(
        _rolled_facts(), [_rolled_reference()], country="uk"
    )
    spec = registry.specs[0]
    assert spec.value == pytest.approx(1_388_543 * 3_175_181 / 3_177_949)
    assert spec.metadata["ledger_value_rolled_from_period"] == "2024"
    assert spec.metadata["ledger_value_rolled_to_period"] == "2025"
    assert spec.metadata["ledger_fact_period"] == "2024"
    grown = compile_ledger_target_references(
        _rolled_facts(numerator=3_300_000), [_rolled_reference()], country="uk"
    )
    assert grown.specs[0].value > 1_388_543


def test__given_a_repeated_base_fact__then_the_roll_forward_refuses():
    # Three facts at one geography are a duplicate, not a set to sum: only a
    # base that names its geographies is summed, one cell for each.
    with pytest.raises(ValueError, match="exactly one cell at its latest period"):
        compile_ledger_target_references(
            _rolled_facts(base_cells=3), [_rolled_reference()], country="uk"
        )


def _district_roll(district_ids: tuple[str, ...], declared: list[str]):
    districts = [
        _ratio_fact(
            key=f"ni-district-{index}",
            measure_id="households_total",
            value=400_000,
            level="local_authority",
            geography_id=district_id,
            period=2024,
        )
        for index, district_id in enumerate(district_ids)
    ]
    population = _rolled_facts()[1:]
    for fact in population:
        fact["geography"]["id"] = "N92000002"
    operands = list(_rolled_reference().value_operands)
    operands[0] = {
        "role": "base",
        "geography_level": "local_authority",
        "geography_id": declared,
    }
    operands[1] = {**operands[1], "geography_id": "N92000002"}
    operands[2] = {**operands[2], "geography_id": "N92000002"}
    reference = _rolled_reference(
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "households_total",
            "geography_level": "country",
            "geography_id": "N92000002",
        },
        value_operands=tuple(operands),
    )
    return [*districts, *population], reference


@pytest.mark.parametrize(
    ("district_ids", "message"),
    [
        (("N09000001",), r"missing \['N09000002'\]"),
        (("N09000001", "N09000002", "N09000002"), r"repeated \['N09000002'\]"),
    ],
)
def test__given_a_district_base_short_or_repeated__then_the_roll_forward_refuses(
    district_ids, message
):
    facts, reference = _district_roll(district_ids, ["N09000001", "N09000002"])
    with pytest.raises(ValueError, match=message):
        compile_ledger_target_references(facts, [reference], country="uk")


def test__given_operands_of_two_series__then_the_ratio_is_not_a_growth():
    facts = _rolled_facts()
    # The denominator counts something else at the same place and period.
    facts[-1]["observed_measure"]["source_concept"] = "another.concept"
    with pytest.raises(ValueError, match="not one series at two periods"):
        compile_ledger_target_references(facts, [_rolled_reference()], country="uk")


@pytest.mark.parametrize(
    ("numerator", "message"),
    [(9_000_000, r"outside \(0.5, 2.0\]"), (1_000_000, r"outside \(0.5, 2.0\]")],
)
def test__given_an_implausible_growth__then_the_roll_forward_refuses(
    numerator: float, message: str
):
    with pytest.raises(ValueError, match=message):
        compile_ledger_target_references(
            _rolled_facts(numerator=numerator), [_rolled_reference()], country="uk"
        )


def test__given_an_operand_without_a_period_pin__then_the_reference_refuses():
    operands = list(_rolled_reference().value_operands)
    operands[1] = {"role": "numerator", "source_measure_id": "population"}
    with pytest.raises(ValueError, match="must pin its own period"):
        _rolled_reference(value_operands=tuple(operands))


def test__given_a_denominator_off_the_base_period__then_the_roll_forward_refuses():
    operands = list(_rolled_reference().value_operands)
    operands[2] = {**operands[2], "period_value": 2025}
    with pytest.raises(ValueError, match="must resolve exactly once|base's period"):
        compile_ledger_target_references(
            _rolled_facts(),
            [_rolled_reference(value_operands=tuple(operands))],
            country="uk",
        )


def test__given_a_base_below_the_reference_geography__then_the_cell_keeps_its_own():
    # Northern Ireland: no NI-wide census household fact exists, so the base
    # is the districts' census cells while the cell stays the nation's.
    districts = [
        _ratio_fact(
            key=f"ni-district-{index}",
            measure_id="households_total",
            value=value,
            level="local_authority",
            geography_id=f"N0900000{index}",
            period=2024,
        )
        for index, value in enumerate((400_000, 368_810), start=1)
    ]
    population = _rolled_facts()[1:]
    for fact in population:
        fact["geography"]["id"] = "N92000002"
    operands = list(_rolled_reference().value_operands)
    operands[0] = {
        "role": "base",
        "geography_level": "local_authority",
        "geography_id": ["N09000001", "N09000002"],
    }
    operands[1] = {**operands[1], "geography_id": "N92000002"}
    operands[2] = {**operands[2], "geography_id": "N92000002"}
    reference = _rolled_reference(
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "households_total",
            "geography_level": "country",
            "geography_id": "N92000002",
        },
        value_operands=tuple(operands),
    )
    spec = compile_ledger_target_references(
        [*districts, *population], [reference], country="uk"
    ).specs[0]
    assert spec.metadata["ledger_value_base_cells"] == "2"
    assert spec.value == pytest.approx(768_810 * 3_175_181 / 3_177_949)
    assert spec.metadata["geography_level"] == "country"
    assert spec.metadata["geography_id"] == "N92000002"


def test__given_a_base_overlay_beyond_geography__then_the_reference_refuses():
    operands = list(_rolled_reference().value_operands)
    operands[0] = {"role": "base", "source_measure_id": "other"}
    with pytest.raises(ValueError, match="only move the base below"):
        _rolled_reference(value_operands=tuple(operands))


def test__given_one_month_keeps_an_established_spec_id__then_the_window_is_one_series():
    # DWP's May 2025 UC area cells keep their established record-set spec id
    # inside the monthly series (PolicyEngine/chronicle#314): the publication,
    # file and parsed table are one, so the window averages them (#1123).
    rows = [
        _window_fact_row(month, value=index)
        for index, month in enumerate(_FISCAL_MONTHS)
    ]
    rows[5]["layout"]["record_set_spec_id"] = "established.selector.spec.v1"
    (target,) = compile_ledger_target_references(
        rows, [_window_reference()], country="us"
    ).specs
    assert target.value == 5.5


def test__given_each_summed_cell_is_its_own_record_set__then_the_window_sums_them():
    # DWP publishes each UC child-count cell as its own record set inside one
    # release, file and table (PolicyEngine/chronicle#314): the window sums
    # the cells and averages the months (#1123).
    rows = _window_cell_rows()
    for row in rows:
        category = row["dimensions"]["entitlement"]
        month = row["period"]["value"]
        row["layout"]["record_set_id"] = f"cms_medicaid.{category}.month{month}"
    (target,) = compile_ledger_target_references(
        rows, [_sum_window_reference()], country="us"
    ).specs
    assert target.value == 31


def test__given_a_summed_cell_changes_record_set_mid_window__then_it_refuses():
    rows = _window_cell_rows()
    for row in rows:
        category = row["dimensions"]["entitlement"]
        month = row["period"]["value"]
        row["layout"]["record_set_id"] = f"cms_medicaid.{category}.month{month}"
    rows[0]["layout"]["record_set_id"] = "cms_medicaid.Other.month2025-04"
    with pytest.raises(ValueError, match="multiple semantic series"):
        compile_ledger_target_references(rows, [_sum_window_reference()], country="us")


def _window_ratio_facts(
    *, numerator: float = 60.0, denominator: float = 80.0
) -> list[dict]:
    facts = [
        _cy_window_fact(key="fy2024", value=304.0, opening_year=2024),
        _cy_window_fact(key="fy2025", value=329.0, opening_year=2025),
        _cy_window_fact(key="fy2026", value=347.0, opening_year=2026),
    ]
    for key, measure_id, value in (
        ("individuals", "individuals_receipts", numerator),
        ("all-buyers", "all_buyers_receipts", denominator),
    ):
        operand = _cy_window_fact(
            key=key,
            value=value,
            opening_year=2024,
            measure_id=measure_id,
            assertion="observation",
        )
        # Another publisher's universe: the operand's entity is its own.
        operand["entity"] = {"name": "return", "role": "sdlt_land_transaction"}
        facts.append(operand)
    return facts


def _window_ratio_reference(**overrides) -> LedgerTargetReference:
    values = {
        "name": "households' SDLT, calendar 2025",
        "ledger_selector": {
            "source_name": "irs_soi",
            "source_measure_id": "total_tax_amount",
            "geography_level": "country",
            "geography_id": "0100000US",
        },
        "value_operation": "calendar_year_window_scaled_by_ratio",
        "value_operands": (
            {"role": "base"},
            {
                "role": "numerator",
                "source_measure_id": "individuals_receipts",
                "period_type": "tax_year",
                "period_value": 2024,
            },
            {
                "role": "denominator",
                "source_measure_id": "all_buyers_receipts",
                "period_type": "tax_year",
                "period_value": 2024,
            },
        ),
        "assertion_policy": "allow_source_projection",
        "entity": "household",
        "measure": "obr/sdlt_households",
        "family": "obr",
        "period": 2025,
    }
    values.update(overrides)
    return LedgerTargetReference(**values)


def test__given_a_window_and_a_pinned_quotient__then_the_window_is_translated() -> None:
    # The OBR's calendar-2025 window of a fiscal-year line, restated for the
    # subset HMRC's own year publishes the share of (microcosm#1095).
    registry = compile_ledger_target_references(
        _window_ratio_facts(), [_window_ratio_reference()], country="uk"
    )

    spec = registry.specs[0]
    window = 0.25 * 304.0 + 0.75 * 329.0
    assert spec.value == pytest.approx(window * 60.0 / 80.0)
    metadata = spec.metadata
    assert metadata["ledger_value_formula"] == (
        "(3/12 * FY2024 + 9/12 * FY2025) * numerator / denominator"
    )
    assert metadata["ledger_value_base"] == repr(window)
    assert metadata["ledger_value_ratio"] == repr(60.0 / 80.0)
    members = json.loads(metadata["ledger_calendar_year_window_members"])
    assert set(members) == {"2024", "2025"}
    # The window's latest year carries the identity; the operands only
    # translate it.
    assert metadata["ledger_aggregate_fact_key"] == "ledger.aggregate_fact.v2:fy2025"


def test__given_a_year_to_table_map__then_the_scaled_window_reads_two_editions() -> (
    None
):
    # The OBR's SDLT line since PolicyEngine/chronicle#397: FY2024-25 in the
    # March edition, FY2025-26 on in October's.
    facts = _window_ratio_facts()
    for fact in facts[:3]:
        year = fact["period"]["value"]
        table, month = _EFO_EDITIONS["march" if year == 2024 else "october"]
        fact["source"] = {**fact["source"], "source_table": table}
        fact["observed_measure"] = {**fact["observed_measure"], "source_table": table}
        fact["layout"] = {
            **fact["layout"],
            "record_set_id": f"obr.efo_{month}.receipts.sdlt.fy{year}",
        }
    reference = _window_ratio_reference(
        ledger_selector={
            "source_name": "irs_soi",
            "source_measure_id": "total_tax_amount",
            "geography_level": "country",
            "geography_id": "0100000US",
            "source_table_by_opening_year": {
                "2024": _EFO_EDITIONS["march"][0],
                "2025": _EFO_EDITIONS["october"][0],
            },
        }
    )
    registry = compile_ledger_target_references(facts, [reference], country="uk")

    assert registry.specs[0].value == pytest.approx(
        (0.25 * 304.0 + 0.75 * 329.0) * 60.0 / 80.0
    )


def test__given_a_complement_numerator__then_its_cells_come_off_the_universe() -> None:
    """The share is the rest of the published universe (microcosm#1095 D14f).

    England's chargeable dwellings less its second homes and empty dwellings
    restate OBR's council tax receipts for the main residences households
    hold.
    """

    numerator, denominator = _window_ratio_reference().value_operands[1:]
    reference = _window_ratio_reference(
        value_operands=(
            {"role": "base"},
            {**numerator, "complement": True},
            denominator,
        )
    )
    registry = compile_ledger_target_references(
        _window_ratio_facts(numerator=20.0), [reference], country="uk"
    )

    spec = registry.specs[0]
    window = 0.25 * 304.0 + 0.75 * 329.0
    assert spec.value == pytest.approx(window * 60.0 / 80.0)
    # The recorded pieces give the value back: the numerator is the complement.
    assert spec.metadata["ledger_value_numerator"] == repr(60.0)
    assert spec.metadata["ledger_value_denominator"] == repr(80.0)
    assert spec.metadata["ledger_value_numerator_rule"] == (
        "the denominator less the listed numerator cells"
    )
    assert spec.metadata["ledger_value_formula"] == (
        "(3/12 * FY2024 + 9/12 * FY2025) * numerator / denominator"
    )
    assert float(spec.metadata["ledger_value_ratio"]) == pytest.approx(0.75)
    # The flag is metadata, never a selector field.
    assert "complement" not in reference_fact_selectors(reference)[1]


@pytest.mark.parametrize(
    "operands",
    [
        (
            {"role": "base"},
            {
                "role": "numerator",
                "source_measure_id": "x",
                "period_type": "tax_year",
                "period_value": 2024,
            },
            {
                "role": "denominator",
                "source_measure_id": "y",
                "period_type": "tax_year",
                "period_value": 2024,
                "complement": True,
            },
        ),
        (
            {"role": "base"},
            {
                "role": "numerator",
                "source_measure_id": "x",
                "period_type": "tax_year",
                "period_value": 2024,
                "complement": False,
            },
            {
                "role": "denominator",
                "source_measure_id": "y",
                "period_type": "tax_year",
                "period_value": 2024,
            },
        ),
    ],
)
def test__given_a_complement_anywhere_but_a_true_numerator__then_it_refuses(
    operands,
) -> None:
    with pytest.raises(ValueError, match="only the numerator may declare complement"):
        _window_ratio_reference(value_operands=operands)


def test__given_a_window_ratio__then_operand_selectors_are_complete_as_declared() -> (
    None
):
    selectors = reference_fact_selectors(_window_ratio_reference())

    assert selectors[1:] == (
        {
            "source_measure_id": "individuals_receipts",
            "period_type": "tax_year",
            "period_value": 2024,
        },
        {
            "source_measure_id": "all_buyers_receipts",
            "period_type": "tax_year",
            "period_value": 2024,
        },
    )


def test__given_a_window_ratio_outside_a_subset_share__then_it_refuses() -> None:
    with pytest.raises(ValueError, match=r"ratio must lie in \(0, 1\]"):
        compile_ledger_target_references(
            _window_ratio_facts(numerator=90.0),
            [_window_ratio_reference()],
            country="uk",
        )


def test__given_a_window_ratio_operand_matching_two_facts__then_it_refuses() -> None:
    facts = _window_ratio_facts()
    duplicate = dict(facts[-1])
    duplicate["aggregate_fact_key"] = "ledger.aggregate_fact.v2:all-buyers-copy"
    duplicate["semantic_fact_key"] = "ledger.semantic_fact.v2:all-buyers-copy"
    facts.append(duplicate)
    with pytest.raises(ValueError, match="matched 2 facts; expected exactly 1"):
        compile_ledger_target_references(
            facts, [_window_ratio_reference()], country="uk"
        )


@pytest.mark.parametrize(
    ("operands", "message"),
    [
        (
            ({"role": "base"}, {"role": "numerator", "source_measure_id": "x"}),
            "ordered base/numerator/denominator",
        ),
        (
            (
                {"role": "base", "source_measure_id": "x"},
                {"role": "numerator", "source_measure_id": "x"},
                {"role": "denominator", "source_measure_id": "y"},
            ),
            "takes no overrides",
        ),
        (
            (
                {"role": "base"},
                {"role": "numerator", "source_measure_id": "x"},
                {
                    "role": "denominator",
                    "source_measure_id": "y",
                    "period_type": "tax_year",
                    "period_value": 2024,
                },
            ),
            "must pin its own period_type and period_value",
        ),
    ],
)
def test__given_malformed_window_ratio_operands__then_the_reference_refuses(
    operands, message
) -> None:
    with pytest.raises(ValueError, match=message):
        _window_ratio_reference(value_operands=operands)


def test__given_window_ratio_operands_of_two_cells__then_each_sums_its_members() -> (
    None
):
    # Individuals' share of SDLT receipts over both property types: each
    # operand sums the residential and the non-residential cell.
    facts = _window_ratio_facts()[:3]
    for key, value in (
        ("ind-residential", 40.0),
        ("ind-non-residential", 20.0),
        ("all-residential", 60.0),
        ("all-non-residential", 20.0),
    ):
        operand = _cy_window_fact(
            key=key,
            value=value,
            opening_year=2024,
            measure_id="receipts",
            assertion="observation",
        )
        operand["entity"] = {"name": "return", "role": "sdlt_land_transaction"}
        facts.append(operand)
    reference = _window_ratio_reference(
        value_operands=(
            {"role": "base"},
            {
                "role": "numerator",
                "aggregate_fact_key": [
                    "ledger.aggregate_fact.v2:ind-residential",
                    "ledger.aggregate_fact.v2:ind-non-residential",
                ],
                "period_type": "tax_year",
                "period_value": 2024,
                "expected_member_count": 2,
            },
            {
                "role": "denominator",
                "aggregate_fact_key": [
                    "ledger.aggregate_fact.v2:all-residential",
                    "ledger.aggregate_fact.v2:all-non-residential",
                ],
                "period_type": "tax_year",
                "period_value": 2024,
                "expected_member_count": 2,
            },
        )
    )

    spec = compile_ledger_target_references(facts, [reference], country="uk").specs[0]

    assert spec.value == pytest.approx((0.25 * 304.0 + 0.75 * 329.0) * 60.0 / 80.0)
    assert spec.metadata["ledger_value_numerator"] == "60.0"
    assert spec.metadata["ledger_value_denominator"] == "80.0"


def _window_ratio_member_facts() -> list[dict]:
    facts = _window_ratio_facts()[:3]
    for key, measure_id, value in (
        ("ind-a", "receipts_a", 40.0),
        ("ind-a-again", "receipts_a", 20.0),
        ("all-a", "all_receipts", 80.0),
    ):
        operand = _cy_window_fact(
            key=key,
            value=value,
            opening_year=2024,
            measure_id=measure_id,
            assertion="observation",
        )
        operand["entity"] = {"name": "return", "role": "sdlt_land_transaction"}
        facts.append(operand)
    return facts


def _window_ratio_member_reference(numerator: dict) -> LedgerTargetReference:
    return _window_ratio_reference(
        value_operands=(
            {"role": "base"},
            {
                "role": "numerator",
                "period_type": "tax_year",
                "period_value": 2024,
                **numerator,
            },
            {
                "role": "denominator",
                "source_measure_id": "all_receipts",
                "period_type": "tax_year",
                "period_value": 2024,
            },
        )
    )


def test__given_a_window_ratio_member_matched_twice__then_it_refuses() -> None:
    # Two facts for one listed member and none for the other add up to the
    # declared total; each member must still match exactly once.
    reference = _window_ratio_member_reference(
        {"source_measure_id": ["receipts_a", "receipts_b"], "expected_member_count": 2}
    )
    with pytest.raises(ValueError, match="matched 2 facts; expected exactly one"):
        compile_ledger_target_references(
            _window_ratio_member_facts(), [reference], country="uk"
        )


def test__given_a_window_ratio_list_unlike_its_count__then_it_refuses() -> None:
    with pytest.raises(ValueError, match="exactly one list-valued selector"):
        compile_ledger_target_references(
            _window_ratio_member_facts(),
            [
                _window_ratio_member_reference(
                    {
                        "source_measure_id": ["receipts_a", "receipts_b", "receipts_c"],
                        "expected_member_count": 2,
                    }
                )
            ],
            country="uk",
        )


@pytest.mark.parametrize(
    ("observation", "period", "moved"),
    [
        ("2026-01", 2024, "2025-01"),
        ("2026-01", "2027", "2028-01"),
        (2026, 2023, 2024),
        # An annual range moves both ends; a prefixed year moves its year.
        ("2025-26", 2024, "2024-25"),
        ("fy2025_26", 2027, "fy2027_28"),
        ("FY2026", 2026, "FY2027"),
        # A restamp to the same period leaves any spelling as it is.
        ("FY2026", 2025, "FY2026"),
        # The ledger's parser reads these as months, so only the year moves.
        ("2011-12", 2024, "2010-12"),
        ("2005-06", 2026, "2006-06"),
        ("2026-1", 2026, "2027-1"),
        # And these as annual ranges, whose two ends move.
        ("2024-2025", 2026, "2025-2026"),
        ("2024_2025", 2024, "2023_2024"),
    ],
)
def test__given_an_observation_period__then_a_restamp_keeps_its_offset(
    observation, period, moved
) -> None:
    """A row that reads DfE's January census after its model year reads the
    census after the new model year once restamped (the review of
    microcosm#1422)."""
    reference = _cy_window_reference(
        value_operation="identity", period=2025, observation_period=observation
    )
    restamped = restamp_reference_period(reference, period)
    assert restamped.period == period
    assert restamped.observation_period == moved
    # Without an observation period only the target period moves.
    plain = restamp_reference_period(
        _cy_window_reference(value_operation="identity"), 2024
    )
    assert plain.period == 2024 and plain.observation_period is None


# The parser reads "FY25" as the year 25: a restamp to it moved "2026-01" to
# "26-01" (the fourth review of microcosm#1422).
@pytest.mark.parametrize("period", ["2025Q1", "FY25"])
def test__given_a_target_period_without_a_year__then_a_restamp_refuses(
    period,
) -> None:
    reference = _cy_window_reference(
        value_operation="identity", period=2025, observation_period="2026-01"
    )
    with pytest.raises(ValueError, match="cannot read a four-digit year"):
        restamp_reference_period(reference, period)


def _typed_observation_reference(
    period_type: str,
    observation: int | str,
    period_match_policy: str = "exact",
) -> LedgerTargetReference:
    selector = dict(_cy_window_reference().ledger_selector)
    if period_type:
        selector["period_type"] = period_type
    return _cy_window_reference(
        value_operation="identity",
        period=2025,
        observation_period=observation,
        ledger_selector=selector,
        period_match_policy=period_match_policy,
    )


@pytest.mark.parametrize(
    ("period_type", "observation", "moved"),
    [
        # Under an annual type the exact-match path reads these as annual
        # ranges, so both ends move.
        ("fiscal_year", "2011-12", "2012-13"),
        ("calendar_year", "2005-06", "2006-07"),
        ("fiscal_year", 2026, 2027),
        # Under month it reads December 2011, so only the year moves.
        ("month", "2011-12", "2012-12"),
        # Untyped, "2026-01" can only be a month.
        ("", "2026-01", "2027-01"),
    ],
)
def test__given_a_typed_exact_selector__then_a_restamp_reads_its_period_type(
    period_type, observation, moved
) -> None:
    """The exact-match path reads an observation period under the selector's
    period_type, so a restamp does too: untyped, "2011-12" + 1 is "2012-12",
    which no fiscal-year fact matches (the fourth review of microcosm#1422)."""
    reference = _typed_observation_reference(period_type, observation)
    assert restamp_reference_period(reference, 2026).observation_period == moved


@pytest.mark.parametrize(
    ("period_type", "observation", "moved"),
    [
        # The selector's type cannot read these, so the cutoff's reading moves.
        ("fiscal_year", "2026-01", "2027-01"),
        ("academic_year", "2026-01", "2027-01"),
        ("month", "2026", "2027"),
        # Both read this as the same range.
        ("fiscal_year", "2025-26", "2026-27"),
        # Without a type the cutoff's December 2011 moves.
        ("", "2011-12", "2012-12"),
    ],
)
def test__given_the_default_policy__then_a_restamp_moves_the_cutoff_it_reads(
    period_type, observation, moved
) -> None:
    """The latest_not_after cutoff reads the observation period untyped, so
    under a fiscal-year selector "2026-01" moves to "2027-01" rather than
    refusing as no fiscal year (the fifth review of microcosm#1422)."""
    reference = _typed_observation_reference(
        period_type, observation, period_match_policy="latest_not_after"
    )
    assert restamp_reference_period(reference, 2026).observation_period == moved


def test__given_an_exact_period_its_selector_type_cannot_read__then_it_is_refused() -> (
    None
):
    # "2026-01" is no fiscal year, so an exact fiscal-year match can never
    # select it.
    with pytest.raises(
        ValueError, match="'2026-01' is not a parseable period under period_type"
    ):
        _typed_observation_reference("fiscal_year", "2026-01")
    # A fiscal year the untyped parser cannot read stands.
    assert (
        _typed_observation_reference("fiscal_year", "2099-00").observation_period
        == "2099-00"
    )


@pytest.mark.parametrize(
    ("period_type", "observation", "policy", "message"),
    [
        # Untyped, an exact match reads "2011-12" as December 2011 against a
        # month fact and as 2011-12 against a fiscal one.
        ("", "2011-12", "exact", "as a month or as an annual range"),
        # The cutoff reads December 2011, and the facts' own "2011-12" alike;
        # a fiscal year later the fact is "2012-13", a calendar year later the
        # cutoff is "2012-12".
        ("fiscal_year", "2011-12", "latest_not_after", "reads it otherwise"),
        ("calendar_year", "2011-12", "latest_not_after", "reads it otherwise"),
        # The parser reads "FY26" as the year 26.
        ("", "FY26", "latest_not_after", "cannot move the period 'FY26'"),
    ],
)
def test__given_a_period_with_no_spelling_a_year_later__then_a_restamp_refuses(
    period_type, observation, policy, message
) -> None:
    reference = _typed_observation_reference(
        period_type, observation, period_match_policy=policy
    )
    with pytest.raises(ValueError, match=message):
        restamp_reference_period(reference, 2026)
    # At its own period it stands.
    assert restamp_reference_period(reference, 2025) == reference


def test__given_a_year_its_type_cannot_read__then_a_shift_refuses() -> None:
    """A month type reads no bare year, so the year is not moved as one (the
    fifth review of microcosm#1422)."""
    assert _shift_period_years(2026, 1, declared_type="fiscal_year") == 2027
    with pytest.raises(ValueError, match="cannot move the period 2026"):
        _shift_period_years(2026, 1, declared_type="month")


def test_scaled_by_ratio_supports_summed_base_and_denominator_members() -> None:
    def _fact(key: str, rs: str, geo: str, dim_val: str | None, value: float) -> dict:
        dims = {"group": dim_val} if dim_val is not None else {}
        return {
            "aggregate_fact_key": key,
            "aggregation": {"method": "sum"},
            "assertion": "observation",
            "dimensions": dims,
            "dimension_labels": {"group": "Group"} if dim_val is not None else {},
            "dimension_value_labels": (
                {"group": {dim_val: dim_val}} if dim_val is not None else {}
            ),
            "entity": {"name": "person"},
            "geography": {"level": "country", "id": geo, "vintage": "v1"},
            "label": f"Fact {key}",
            "layout": {"record_set_id": rs},
            "observed_measure": {
                "source_name": "msd",
                "source_concept": "recipients",
                "source_measure_id": "recipients",
                "unit": "count",
            },
            "period": {"type": "month", "value": "2026-06"},
            "value": value,
        }

    facts = [
        _fact("k_a1", "rs_age", "NZ", "80_84", 100.0),
        _fact("k_a2", "rs_age", "NZ", "85_89", 50.0),
        _fact("k_a3", "rs_age", "NZ", "65_79", 350.0),
        _fact("k_t1", "rs_ta", "ta-1", None, 200.0),
        _fact("k_t2", "rs_ta", "ta-2", None, 250.0),
    ]
    ref = LedgerTargetReference(
        name="nzs_80_plus_domestic",
        entity="person",
        measure="receives_nz_super",
        period="2026-06",
        family="superannuation",
        ledger_selector={
            "source_name": "msd",
            "source_measure_id": "recipients",
            "source_concept": "recipients",
            "entity_name": "person",
            "period_type": "month",
            "period_value": "2026-06",
            "geography_level": "country",
            "geography_id": "NZ",
            "geography_vintage": "v1",
            "record_set_id": "rs_age",
            "dimensions": ["group"],
            "dimension_values": {"group": ["80_84", "85_89"]},
        },
        value_operation="scaled_by_ratio",
        value_operands=(
            {"role": "base", "expected_member_count": 2},
            {
                "role": "numerator",
                "expected_member_count": 2,
                "record_set_id": "rs_ta",
                "geography_id": ["ta-1", "ta-2"],
                "aggregate_fact_key": ["k_t1", "k_t2"],
                "dimensions": [],
            },
            {
                "role": "denominator",
                "expected_member_count": 3,
                "record_set_id": "rs_age",
                "geography_id": "NZ",
                "dimensions": ["group"],
                "dimension_values": {"group": ["65_79", "80_84", "85_89"]},
            },
        ),
    )
    reg = compile_ledger_target_references(facts, [ref], country="nz")
    # base = 100 + 50 = 150; numerator = 200 + 250 = 450; denominator = 500 -> 135.0
    assert reg.specs[0].value == pytest.approx(135.0)

    # Inherited period works across distinct geography vintages and entities.
    cross_facts = [
        {
            **_fact("k_a1", "rs_age", "NZ", "80_84", 100.0),
            "geography": {"level": "country", "id": "NZ", "vintage": "nz_v1"},
        },
        {
            **_fact("k_a2", "rs_age", "NZ", "85_89", 50.0),
            "geography": {"level": "country", "id": "NZ", "vintage": "nz_v1"},
        },
        {
            **_fact("k_a3", "rs_age", "NZ", "65_79", 350.0),
            "geography": {"level": "country", "id": "NZ", "vintage": "nz_v1"},
        },
        {
            **_fact("k_t1", "rs_ta", "ta-1", None, 200.0),
            "geography": {
                "level": "local_authority",
                "id": "ta-1",
                "vintage": "ta_2025",
            },
            "entity": {"name": "household"},
        },
        {
            **_fact("k_t2", "rs_ta", "ta-2", None, 250.0),
            "geography": {
                "level": "local_authority",
                "id": "ta-2",
                "vintage": "ta_2025",
            },
            "entity": {"name": "household"},
        },
    ]
    inherited_ref = replace(
        ref,
        ledger_selector={**ref.ledger_selector, "geography_vintage": "nz_v1"},
        value_operands=(
            {"role": "base", "expected_member_count": 2},
            {
                "role": "numerator",
                "expected_member_count": 2,
                "record_set_id": "rs_ta",
                "geography_id": ["ta-1", "ta-2"],
                "geography_vintage": "ta_2025",
                "entity_name": "household",
                "aggregate_fact_key": ["k_t1", "k_t2"],
                "dimensions": [],
            },
            {
                "role": "denominator",
                "expected_member_count": 3,
                "record_set_id": "rs_age",
                "geography_id": "NZ",
                "geography_vintage": "nz_v1",
                "dimensions": ["group"],
                "dimension_values": {"group": ["65_79", "80_84", "85_89"]},
            },
        ),
    )
    assert compile_ledger_target_references(
        cross_facts, [inherited_ref], country="nz"
    ).specs[0].value == pytest.approx(135.0)

    # Direct target_spec_from_ledger_reference refuses duplicate members and period mismatch.
    with pytest.raises(ValueError, match="matched 2 facts"):
        target_spec_from_ledger_reference(
            (facts[0], facts[0], facts[3], facts[4], facts[0], facts[1], facts[2]),
            ref,
            country="nz",
        )
    wrong_period = {**facts[3], "period": {"type": "month", "value": "2026-07"}}
    with pytest.raises(ValueError, match="disagrees with its declared selector"):
        target_spec_from_ledger_reference(
            (facts[0], facts[1], wrong_period, facts[4], facts[0], facts[1], facts[2]),
            ref,
            country="nz",
        )
    unpinned_ref = replace(
        ref,
        ledger_selector={
            k: v
            for k, v in ref.ledger_selector.items()
            if k not in {"period_type", "period_value"}
        },
        period="2026-07",
    )
    with pytest.raises(ValueError, match="same period"):
        target_spec_from_ledger_reference(
            (facts[0], facts[1], wrong_period, facts[4], facts[0], facts[1], facts[2]),
            unpinned_ref,
            country="nz",
        )

    # Refuses top-level expected_member_count and non-positive/boolean operand counts.
    with pytest.raises(ValueError, match="not on the top-level reference"):
        replace(ref, expected_member_count=2)
    with pytest.raises(ValueError, match="positive integer"):
        replace(
            ref,
            value_operands=(
                {"role": "base", "expected_member_count": True},
                *ref.value_operands[1:],
            ),
        )
    with pytest.raises(ValueError, match="positive integer"):
        replace(
            ref,
            value_operands=(
                *ref.value_operands[:2],
                {**ref.value_operands[2], "expected_member_count": 0},
            ),
        )

    # Under-pinned multi-member operand without a list-valued pin refuses.
    wildcard_ref = replace(
        ref,
        value_operands=(
            {"role": "base", "expected_member_count": 2},
            ref.value_operands[1],
            {
                "role": "denominator",
                "expected_member_count": 3,
                "record_set_id": "rs_age",
                "geography_id": "NZ",
            },
        ),
    )
    with pytest.raises(ValueError, match="at least one list-valued member pin"):
        compile_ledger_target_references(facts, [wildcard_ref], country="nz")


def _shared_agency_facts() -> list[dict]:
    return [
        _hierarchy_member_fact(
            f"row-{program}",
            value=value,
            dimensions={"program": program, "administering_entity": "office"},
            dimension_labels={"program": "Program", "administering_entity": "Agency"},
            dimension_value_labels={
                "program": {program: program.title()},
                "administering_entity": {"office": "Local office"},
            },
            layout={
                "record_set_id": "benefits",
                "measure_id": "adjusted_gross_income",
                "groupby_dimension": "program",
                "groupby_dimension_label": "Program",
                "groupby_value_id": "office",
                "groupby_value_label": "Local office",
                "groupby_ordinal": 1,
            },
        )
        for program, value in (("heat", 12.0), ("water", 35.0))
    ]


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_agency_rows_keep_each_program(reverse: bool) -> None:
    facts = _shared_agency_facts()
    if reverse:
        facts.reverse()
    references = [
        _exact_agi_reference(
            name=program,
            ledger_selector={
                "layout_groupby_value_id": "office",
                "dimension_values": {"program": program},
            },
        )
        for program in ("heat", "water")
    ]
    registry = compile_ledger_target_references(facts, references, country="us")
    assert [(s.name, s.value) for s in registry.specs] == [("heat", 12), ("water", 35)]
    for spec in registry.specs:
        program, agency = spec.hierarchy.dimensions
        assert program == HierarchyDimension(
            id="program",
            label="Program",
            value_id=spec.name,
            value_label=spec.name.title(),
        )
        assert agency.value_id == "office"
        assert spec.metadata["ledger_filter_program"] == spec.name
        assert spec.metadata["ledger_layout_groupby_value_id"] == spec.name
        assert spec.metadata["ledger_layout_groupby_value_label"] == spec.name.title()


def test_shared_agency_sum_has_no_single_program() -> None:
    (total,) = compile_ledger_target_references(
        _shared_agency_facts(), [_sum_hierarchy_reference()], country="us"
    ).specs
    assert total.value == 47
    assert total.metadata["ledger_member_fact_count"] == "2"
    assert total.metadata["ledger_aggregation_varying_dimensions"] == '["program"]'
    assert "ledger_filter_program" not in total.metadata
    assert "ledger_layout_groupby_value_id" not in total.metadata
    assert "ledger_layout_groupby_value_label" not in total.metadata
    assert [d.id for d in total.hierarchy.dimensions] == ["administering_entity"]


def test_shared_agency_selector_names_both_conflicting_facts() -> None:
    facts = _shared_agency_facts()
    reference = _exact_agi_reference(
        ledger_selector={"layout_groupby_value_id": "office"}
    )
    with pytest.raises(ValueError, match="matched multiple Ledger facts") as error:
        compile_ledger_target_references(facts, [reference], country="us")
    for fact in facts:
        assert fact["aggregate_fact_key"] in str(error.value)


def test_same_agency_in_separate_tables_keeps_the_source_row_name() -> None:
    heat, water = _shared_agency_facts()
    water["layout"]["record_set_id"] = "other_table"
    reference = _exact_agi_reference(
        ledger_selector={"dimension_values": {"program": "heat"}}
    )
    (spec,) = compile_ledger_target_references(
        [heat, water], [reference], country="us"
    ).specs
    assert spec.hierarchy.dimensions[0].value_id == "office"
    assert spec.metadata["ledger_layout_groupby_value_id"] == "office"


def test_shared_agency_selection_groups_by_measured_program() -> None:
    facts = _shared_agency_facts()
    mapping = LedgerTargetMapping(
        measure_by_concept={
            "us:statutes/26/62#adjusted_gross_income": "adjusted_gross_income"
        },
        filter_by_source_record_id={
            fact["lineage"]["source_record_id"]: fact["dimensions"]["program"]
            for fact in facts
        },
    )
    selection = select_ledger_targets(iter(facts), mapping)
    assert not selection.unsupported
    assert [
        (spec.metadata["ledger_layout_groupby_value_id"], spec.value)
        for spec in selection.specs
    ] == [("heat", 12), ("water", 35)]
