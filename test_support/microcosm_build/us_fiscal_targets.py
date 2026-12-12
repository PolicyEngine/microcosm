# ruff: noqa: F401

import importlib.util
import inspect
import json
import math
import re
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

import pytest

from microcosm.build import nonnegative_columns_gate, target_profile_coverage_gate
from microcosm.build.us_runtime import (
    US_FISCAL_MACRO_REALISM_BANDS,
    US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS,
    US_FISCAL_TARGET_COVERAGE_REQUIREMENTS,
    US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES,
    US_FISCAL_TARGET_REFERENCES,
    US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS,
    US_FISCAL_TARGET_SUPPORT_EXCLUSIONS,
    US_JCT_TAX_EXPENDITURE_REFORMS,
    US_NONNEGATIVE_SOURCE_OUTPUTS,
    US_SOI_FISCAL_TARGET_REFERENCES,
    US_STATE_INCOME_TAX_TARGET_REFERENCES,
    SimpleTaxExpenditureReform,
    compile_us_fiscal_target_registry,
    fiscal_targets,
    us_fiscal_target_exclusion_receipt,
)
from microcosm.build.us_runtime.congressional_district_vintage import (
    CURRENT_CONGRESSIONAL_DISTRICT_PREFIX,
    congressional_district_label,
)
from microcosm.build.us_runtime.fiscal_targets import (
    _M_CHIP_STATE_FIPS,
    US_JCT_TAX_EXPENDITURE_TARGET_REFERENCES,
)
from microcosm.calibrate.geography_constants import (
    US_STATE_FIPS_TO_NAME,
    US_STATE_FIPS_TO_POSTAL,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


def _fixture_geography_name(geography_id: str) -> str:
    """The name Chronicle facts carry for a US geography id.

    A US registry refuses one geography id with two labels (microcosm#1335),
    and a ledger target takes its label from its facts' geography name, so
    every fixture fact names an id the way the production facts do.
    """

    if geography_id == "0100000US":
        return "United States"
    if geography_id.startswith("0400000US"):
        state_fips = geography_id.removeprefix("0400000US")
    elif geography_id.startswith(CURRENT_CONGRESSIONAL_DISTRICT_PREFIX):
        state_fips = geography_id.removeprefix(CURRENT_CONGRESSIONAL_DISTRICT_PREFIX)[
            :2
        ]
    else:
        state_fips = None
    if state_fips not in US_STATE_FIPS_TO_NAME:
        # Territories and other ids outside the 50 states and DC.
        return f"Test geography {geography_id}"
    if geography_id.startswith("0400000US"):
        return US_STATE_FIPS_TO_NAME[state_fips]
    return congressional_district_label(geography_id)


REFERENCE_JCT_TAX_EXPENDITURE_TARGETS = {
    "salt_deduction": "jct.tax_expenditures.fy2024.salt_deduction.revenue_loss",
    "medical_expense_deduction": (
        "jct.tax_expenditures.fy2024.medical_expense_deduction.revenue_loss"
    ),
    "charitable_deduction": (
        "jct.tax_expenditures.fy2024.charitable_deduction.revenue_loss"
    ),
    "deductible_mortgage_interest": (
        "jct.tax_expenditures.fy2024.deductible_mortgage_interest.revenue_loss"
    ),
    "qualified_business_income_deduction": (
        "jct.tax_expenditures.fy2024.qualified_business_income_deduction.revenue_loss"
    ),
    "self_employed_health_insurance_ald": (
        "jct.tax_expenditures.fy2024.self_employed_health_insurance_deduction.revenue_loss"
    ),
    "health_savings_account_ald": (
        "jct.tax_expenditures.fy2024.health_savings_account_deduction.revenue_loss"
    ),
    "student_loan_interest_ald": (
        "jct.tax_expenditures.fy2024.student_loan_interest_deduction.revenue_loss"
    ),
    "self_employed_pension_contribution_ald": (
        "jct.tax_expenditures.fy2024.self_employed_pension_contribution_deduction.revenue_loss"
    ),
    "traditional_ira_contributions": (
        "jct.tax_expenditures.fy2024.traditional_ira_deduction.revenue_loss"
    ),
    "cdcc": (
        "jct.tax_expenditures.fy2024.cdcc_and_employer_child_care_exclusion.revenue_loss"
    ),
}

REFERENCE_PROGRAM_TARGET_ROLES = {
    "federal_income_tax_total",
    "social_security_total",
    "ssi_total",
    "snap_total",
    "unemployment_compensation_total",
    "ssa_retirement_total",
    "ssa_disability_total",
    "ssa_survivors_total",
    "ssa_dependents_total",
    "eitc_total",
    "refundable_ctc_total",
    "ctc_total",
    "aca_spending",
    "aca_enrollment",
    "medicaid_enrollment",
    "medicaid_chip_enrollment",
    "chip_enrollment",
    "medicare_part_b_premium_total",
}

REFERENCE_DEDUCTION_TARGET_ROLES = {
    "itemized_deduction_total",
    "salt_deduction_total",
    "medical_expense_deduction_total",
}

CENSUS_PEP_AGE_GROUPS = (
    "0_to_4",
    "5_to_9",
    "10_to_14",
    "15_to_19",
    "20_to_24",
    "25_to_29",
    "30_to_34",
    "35_to_39",
    "40_to_44",
    "45_to_49",
    "50_to_54",
    "55_to_59",
    "60_to_64",
    "65_to_69",
    "70_to_74",
    "75_to_79",
    "80_to_84",
    "85_plus",
)


_OTHER_INCOME_TABLE_1_4_MEASURES = tuple(
    f"other_income_net_{side}_{measure}"
    for side in ("income", "loss")
    for measure in ("amount", "returns")
)


def _other_income_table_1_4_facts(tax_years) -> list[dict[str, object]]:
    return [
        _soi_taxable_interest_fact(
            tax_year,
            source_record_id=f"irs_soi.ty{tax_year}.table_1_4.all.{measure}",
            value=1_000_000_000,
            measure_id=measure,
            layout_record_set_id=f"irs_soi.ty{tax_year}.table_1_4",
        )
        for tax_year in tax_years
        for measure in _OTHER_INCOME_TABLE_1_4_MEASURES
    ]


_W2_TIPS_RETURN_COUNT = (
    "irs_soi.ty{year}.form_w2_social_security_tips."
    "box_7_social_security_tips.return_count"
)


def _w2_tips_return_count_fact(tax_year: int) -> dict[str, object]:
    return _dynamic_ledger_fact(
        source_record_id=_W2_TIPS_RETURN_COUNT.format(year=tax_year),
        source_name="irs_soi",
        measure_id="return_count",
        value=6_038_613,
        period_value=tax_year,
        layout_record_set_id=f"irs_soi.ty{tax_year}.form_w2_social_security_tips",
        groupby_dimension="irs_soi.form_w2_item",
        groupby_value_id="box_7_social_security_tips",
    )


def _cd_column_fact(
    measure_id: str,
    source_column_id: str,
    *,
    groupby_value_id: str = "us",
    geography_level: str = "country",
    geography_id: str = "0100000US",
    value: float = 1_000_000.0,
) -> dict[str, object]:
    """A congressional-district fact read from IRS column ``source_column_id``,
    as every pinned-feed fact records in ``layout.source_column_id``."""
    fact = _soi_congressional_district_fact(
        measure_id,
        value,
        groupby_value_id=groupby_value_id,
        geography_level=geography_level,
        geography_id=geography_id,
    )
    fact["layout"]["source_column_id"] = source_column_id
    return fact


def _exclusion_rule_synthetic_feed(monkeypatch):
    """Synthetic facts that exercise every receipt rule, and each rule's ids.

    The register holds no bypass since d179, so this reviews a synthetic one:
    a taxable-interest cell excluded at ty2023 with its ty2020 vintage
    allowlisted. The congressional-district SALT facts read the income-tax
    column N18425/A18425 that the pinned feed labels as the limited deduction,
    and one reads N18460, the column a corrected package would read, which
    must compile.
    """
    tanf = (
        "hhs_acf_tanf.fy2024.cash_assistance.ar."
        "basic_assistance_excluding_relative_foster_care_and_adoption_guardianship."
        "all_funds"
    )
    interest_excluded = "irs_soi.ty2023.table_1_4.all.taxable_interest_amount"
    interest_bypass = "irs_soi.ty2020.table_1_4.all.taxable_interest_amount"
    monkeypatch.setitem(
        US_FISCAL_TARGET_SUPPORT_EXCLUSIONS,
        interest_excluded,
        "test: synthetic exclusion",
    )
    monkeypatch.setitem(
        US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES,
        interest_bypass,
        "test: reviewed bypass",
    )
    facts = [
        *_other_income_table_1_4_facts((2020, 2021, 2022, 2023)),
        *(
            _cms_state_enrollment_fact(
                month, state=state, state_fips=state_fips, value=100_000
            )
            for state, state_fips in (("ca", "06"), ("oh", "39"), ("tx", "48"))
            for month in ("2024-12", "2025-12")
        ),
        _dynamic_ledger_fact(
            source_record_id=tanf,
            source_name="hhs_acf_tanf",
            measure_id="all_funds",
            value=123_000_000,
            geography_level="state",
            geography_id="0400000US05",
            groupby_value_id="ar",
        ),
        _w2_tips_return_count_fact(2023),
        _w2_tips_return_count_fact(2020),
        *(
            _soi_taxable_interest_fact(
                tax_year,
                source_record_id=source_record_id,
                value=240_000_000_000,
                layout_record_set_id=f"irs_soi.ty{tax_year}.table_1_4",
            )
            for tax_year, source_record_id in (
                (2023, interest_excluded),
                (2020, interest_bypass),
            )
        ),
    ]
    salt_excluded = [
        _cd_column_fact("limited_state_local_taxes_returns", "N18425"),
        _cd_column_fact("limited_state_local_taxes_amount", "A18425"),
        _cd_column_fact(
            "limited_state_local_taxes_amount",
            "A18425",
            groupby_value_id="hi_total",
            geography_level="state",
            geography_id="0400000US15",
        ),
    ]
    salt_kept = _cd_column_fact(
        "limited_state_local_taxes_returns",
        "N18460",
        groupby_value_id="hi_total",
        geography_level="state",
        geography_id="0400000US15",
    )
    facts = [*facts, *salt_excluded, salt_kept]
    expected = {
        "reviewed_exclusion": sorted([tanf, interest_excluded]),
        "source_column_concept_exclusion": sorted(
            fact["lineage"]["source_record_id"] for fact in salt_excluded
        ),
        "all_vintage_reviewed_exclusion": sorted(
            [
                *(
                    f"irs_soi.ty{tax_year}.table_1_4.all.{measure}"
                    for tax_year in (2020, 2021, 2022, 2023)
                    for measure in _OTHER_INCOME_TABLE_1_4_MEASURES
                ),
                _W2_TIPS_RETURN_COUNT.format(year=2020),
                _W2_TIPS_RETURN_COUNT.format(year=2023),
            ]
        ),
        "m_chip_state_chip_enrollment": sorted(
            f"cms_medicaid.month{month}.state_enrollment.{state}.total_chip_enrollment"
            for state in ("ca", "oh")
            for month in ("2024_12", "2025_12")
        ),
        "allowlisted_vintage_bypass": [interest_bypass],
    }
    return facts, expected


# The pinned-feed checks below run only where the pinned Chronicle feed sits at
# the target-parity generator's default path; CI has no feed and skips them, so
# the compile-time vintage guard is the enforcement and these pin the outcome.


def _load_repo_tool(name: str):
    path = _TEST_PATHS.repository / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pinned_feed_facts():
    """The pinned Chronicle feed's facts, digest-checked against the pin."""
    feed_path = _load_repo_tool("build_us_target_parity_manifest").DEFAULT_FEED_PATH
    if not feed_path.exists():
        pytest.skip(f"pinned feed not present at {feed_path}")
    from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
    from microcosm.build.us_runtime.chronicle_feed import load_us_chronicle_feed

    return load_ledger_consumer_artifact(
        feed_path,
        expected_facts_sha256=load_us_chronicle_feed().facts_sha256,
        expected_manifest_sha256=None,
    ).facts


@pytest.fixture(scope="module")
def pinned_feed_national_state_surface(pinned_feed_facts):
    """Compile the pinned feed as the release does: compile, Medicaid
    substitutions, then ``--target-surface national_state``."""
    from microcosm.build.us_runtime import (
        apply_us_medicaid_enrollment_substitutions,
        default_congressional_district_vintage_crosswalk_path,
        load_congressional_district_vintage_crosswalk,
    )
    from microcosm.calibrate import TargetRegistry

    facts = pinned_feed_facts
    crosswalk = load_congressional_district_vintage_crosswalk(
        default_congressional_district_vintage_crosswalk_path()
    )
    registry = compile_us_fiscal_target_registry(
        facts,
        target_period=2024,
        congressional_district_vintage_crosswalk=crosswalk,
        age_targets=True,
    )
    registry, _ = apply_us_medicaid_enrollment_substitutions(registry)
    builder = _load_repo_tool("build_us_fiscal_refresh_release")
    specs, _ = builder._select_target_surface(registry.specs, "national_state")
    receipt = us_fiscal_target_exclusion_receipt(
        facts,
        target_period=2024,
        congressional_district_vintage_crosswalk=crosswalk,
    )
    return registry, TargetRegistry(specs, country="us"), receipt


def _usda_snap_caseload_fact(
    *,
    measure_id: str,
    value: float,
    record_set_slug: str = "national_average_monthly_households",
    value_id: str = "national_total",
    geography_level: str = "country",
    geography_id: str = "0100000US",
    entity_name: str = "household",
) -> dict[str, object]:
    record_set_id = f"usda_snap.fy2024.{record_set_slug}"
    source_record_id = f"{record_set_id}.{value_id}.{measure_id}"
    return {
        "label": f"Test label for {source_record_id}",
        "aggregate_fact_key": f"ledger.aggregate_fact.v2:{source_record_id}",
        "semantic_fact_key": f"ledger.semantic_fact.v2:{source_record_id}",
        "legacy_fact_key": f"ledger.fact.v1:{source_record_id}",
        "lineage": {"source_record_id": source_record_id},
        "value": value,
        "period": {"type": "fiscal_year", "value": "2024"},
        "entity": {"name": entity_name},
        "aggregation": {"method": "mean"},
        "geography": {
            "level": geography_level,
            "id": geography_id,
            "name": _fixture_geography_name(geography_id),
        },
        "dimensions": {},
        "dimension_labels": {
            "usda_snap.summary_scope": "SNAP summary scope",
        },
        "dimension_value_labels": {
            "usda_snap.summary_scope": {
                value_id: f"Test SNAP summary scope {value_id}",
            }
        },
        "universe_constraints": {"constraints": []},
        "layout": {
            "record_set_id": record_set_id,
            "groupby_dimension": "usda_snap.summary_scope",
            "groupby_dimension_label": "SNAP summary scope",
            "groupby_value_id": value_id,
            "groupby_value_label": f"Test SNAP summary scope {value_id}",
            "measure_id": measure_id,
        },
        "observed_measure": {
            "source_name": "usda_snap",
            "source_table": (
                "SNAP Monthly State Participation and Benefit Summary FY69 to current"
            ),
            "source_measure_id": measure_id,
            "source_concept": f"usda_snap.{measure_id}",
            "unit": "count",
        },
        "source": {
            "source_name": "usda_snap",
            "source_table": (
                "SNAP Monthly State Participation and Benefit Summary FY69 to current"
            ),
            "source_file": "FY24.xlsx",
            "vintage": "fiscal_year_2024",
            "url": "https://www.fns.usda.gov/pd/supplemental-nutrition-assistance-program-snap",
        },
    }


def _ssa_ssi_by_area_fact(
    *,
    measure_id: str,
    value: float,
    record_set_concept: str,
    area_category: str,
    geography_level: str = "country",
    geography_id: str = "0100000US",
) -> dict[str, object]:
    """A synthetic SSA OASDI/SSI ledger fact (source_name ``ssa``).

    ``record_set_concept`` is one of ``ssi_recipients.by_area_category``,
    ``ssi_payments.by_area_category`` or ``oasdi_ssi_payments``;
    ``area_category`` is the fused area+category groupby value id
    (``all_areas_total``, ``alabama_aged``, ``ssi_payments`` …).
    """
    record_set_id = f"ssa_supplement.cy2024.{record_set_concept}"
    source_record_id = f"{record_set_id}.{area_category}.{measure_id}"
    # On the feed the OASDI and SSI payment totals share one concept and a
    # dimension names the program, so each program is its own quantity.
    dimensions = (
        {"us_social_security_and_ssi.program_payment_type": area_category}
        if record_set_concept == "oasdi_ssi_payments"
        else None
    )
    return _dynamic_ledger_fact(
        source_record_id=source_record_id,
        source_name="ssa",
        measure_id=measure_id,
        value=value,
        geography_level=geography_level,
        geography_id=geography_id,
        dimensions=dimensions,
        groupby_dimension="ssa_supplement.area_category",
        groupby_value_id=area_category,
        layout_record_set_id=record_set_id,
    )


def _ssa_ssi_by_age_fact(
    *,
    groupby_value_id: str,
    value: float,
    universe_constraints: list[dict[str, object]],
) -> dict[str, object]:
    record_set_id = "ssa_ssi_monthly.month2024_12.ssi_federal_payment_recipients.by_age"
    return _dynamic_ledger_fact(
        source_record_id=f"{record_set_id}.{groupby_value_id}.recipient_count",
        source_name="ssa",
        measure_id="recipient_count",
        value=value,
        period_value=2024,
        layout_record_set_id=record_set_id,
        groupby_value_id=groupby_value_id,
        universe_constraints=universe_constraints,
    )


def _bea_national_fact(
    *,
    record_set_concept: str,
    measure_id: str,
    groupby_value_id: str,
    value: float,
) -> dict[str, object]:
    record_set_id = f"bea_nipa.cy2024.{record_set_concept}"
    source_record_id = f"{record_set_id}.{groupby_value_id}.{measure_id}"
    return _dynamic_ledger_fact(
        source_record_id=source_record_id,
        source_name="bea",
        measure_id=measure_id,
        value=value,
        groupby_value_id=groupby_value_id,
        layout_record_set_id=record_set_id,
    )


def _ledger_fact_for_reference(reference, *, value: float) -> dict[str, object]:
    selector = dict(reference.ledger_selector)
    dimensions = dict(selector.get("dimensions") or {})
    source_name = str(selector.get("source_name") or reference.family)
    source_table = str(selector.get("source_table") or f"{source_name} table")
    source_measure_id = str(
        selector.get("source_measure_id")
        or selector.get("layout_measure_id")
        or reference.measure
        or reference.name
    )
    period_value = selector.get("period_value") or reference.period
    geography_level = str(selector.get("geography_level") or "country")
    geography_id = str(selector.get("geography_id") or "0100000US")
    entity_name = str(selector.get("entity_name") or reference.entity)
    fact_id = _fact_id(reference.name, period_value)
    return {
        "label": f"Test label for {reference.name}",
        "aggregate_fact_key": f"ledger.aggregate_fact.v2:{fact_id}",
        "semantic_fact_key": f"ledger.semantic_fact.v2:{fact_id}",
        "legacy_fact_key": f"ledger.fact.v1:{fact_id}",
        "lineage": {"source_record_id": reference_source_record_id(reference)},
        "value": value,
        "period": {
            "type": str(selector.get("period_type") or "tax_year"),
            "value": period_value,
        },
        "entity": {"name": entity_name},
        "aggregation": {"method": "sum"},
        "geography": {
            "level": geography_level,
            "id": geography_id,
            "name": _fixture_geography_name(geography_id),
        },
        "dimensions": dimensions,
        "layout": {
            "record_set_id": str(
                selector.get("layout_record_set_id") or f"{source_name}.record_set"
            ),
            "groupby_dimension": str(selector.get("layout_groupby_dimension") or ""),
            "groupby_value_id": str(selector.get("layout_groupby_value_id") or "all"),
            "measure_id": source_measure_id,
        },
        "observed_measure": {
            "source_name": source_name,
            "source_table": source_table,
            "source_measure_id": source_measure_id,
            "source_concept": str(selector.get("source_concept") or source_measure_id),
            "unit": "usd",
        },
        "source": {
            "source_name": source_name,
            "source_table": source_table,
            "vintage": str(period_value),
            "url": f"https://example.org/{fact_id}",
        },
    }


def packaged_reference_facts() -> list[dict[str, object]]:
    return [
        _ledger_fact_for_reference(reference, value=index + 1)
        for index, reference in enumerate(US_FISCAL_TARGET_REFERENCES)
    ]


def _with_universe_key(universe: str, fact: dict[str, object]) -> dict[str, object]:
    """A fact with the universe key that the feed gives its return universe.

    The feed states the return universe of each IRS table, and a Ledger cell
    reads its key (:mod:`microcosm.build.ledger_cells`), so rows of two
    universes are two cells. Only the key is set: the universe's domain also
    steers the US materialization, which these fixtures leave as it is.
    """

    fact["universe_constraint_set_key"] = (
        f"ledger.universe_constraint_set.v2:{universe}"
    )
    return fact


#: The return universe of an IRS table, by the part of its record set id that
#: names it, for the tables whose universe is not all returns.
_FEED_UNIVERSES = {
    "itemized_all_returns": "individual_income_tax_returns_with_itemized_deductions",
    "all_returns_excluding_dependents": (
        "individual_income_tax_returns_excluding_dependents"
    ),
}


def _with_feed_universe(fact: dict[str, object]) -> dict[str, object]:
    """A fact with the universe key of its table, read from its record set id."""

    record_set = str(fact["layout"]["record_set_id"])
    for part, universe in _FEED_UNIVERSES.items():
        if part in record_set:
            return _with_universe_key(universe, fact)
    return fact


def table_4_3_universe_bridge_nesting():
    """The declared national SOI pass, with row 2 of microcosm#1760 as it was
    declared until the re-pin to Chronicle 00151520: the Table 4.3 rows over
    the returns excluding dependents controlled the taxable interest rows,
    through a universe bridge. Since Table 1.4 gives taxable interest over
    all returns (chronicle#463), no declared pair has a universe bridge, so
    the tests of the bridge declare it here."""

    from dataclasses import replace

    from microcosm.build.us_runtime.cross_grain_declarations import (
        us_national_soi_nesting,
    )

    declared = us_national_soi_nesting()
    return replace(
        declared,
        pairs=tuple(
            replace(
                pair,
                control_record_set_family="table_4_3",
                control_universe="returns_excluding_dependents",
            )
            if pair.lower_measure
            in ("taxable_interest_amount", "taxable_interest_returns")
            else pair
            for pair in declared.pairs
        ),
    )


@pytest.fixture
def table_4_3_universe_bridge(monkeypatch):
    """The compile's national SOI pass reads
    :func:`table_4_3_universe_bridge_nesting`."""

    monkeypatch.setattr(
        fiscal_targets, "us_national_soi_nesting", table_4_3_universe_bridge_nesting
    )


def _soi_eitc_total_fact(
    source_period: int,
    *,
    measure_id: str,
    value: float,
) -> dict[str, object]:
    source_record_id = (
        f"irs_soi.ty{source_period}.table_2_5.eitc_all_returns.total.{measure_id}"
    )
    return _with_universe_key(
        "individual_income_tax_returns_with_earned_income_credit",
        _dynamic_ledger_fact(
            source_record_id=source_record_id,
            source_name="irs_soi",
            measure_id=measure_id,
            value=value,
            period_value=source_period,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id=f"irs_soi.ty{source_period}.table_2_5.eitc_all_returns",
            groupby_dimension="irs_soi.eitc_return_group",
            groupby_value_id="total",
        ),
    )


def _soi_eitc_filing_season_total_fact(
    *,
    measure_id: str,
    value: float,
) -> dict[str, object]:
    source_record_id = (
        "irs_soi.ty2024.filing_season_week47.eitc_all_returns."
        f"earned_income_credit.{measure_id}"
    )
    suffix = "count" if measure_id.endswith("_returns") else "amount"
    return _with_universe_key(
        "all_individual_income_tax_returns",
        _dynamic_ledger_fact(
            source_record_id=source_record_id,
            source_name="irs_soi",
            measure_id=measure_id,
            value=value,
            period_value=2024,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id=(
                f"irs_soi.ty2024.filing_season_week47.eitc_all_returns.{suffix}"
            ),
            groupby_dimension="irs_soi.filing_season_line",
            groupby_value_id="earned_income_credit",
        ),
    )


def _soi_eitc_table_2_5_total_fact(
    source_period: int,
    *,
    measure_id: str,
    value: float,
) -> dict[str, object]:
    """The Table 2.5 total of all returns, as the pinned feed gives it: the
    total of the table whose cells are the decomposition."""

    return _dynamic_ledger_fact(
        source_record_id=(
            f"irs_soi.ty{source_period}.table_2_5.eitc_all_returns.total.{measure_id}"
        ),
        source_name="irs_soi",
        measure_id=measure_id,
        value=value,
        period_value=source_period,
        dimensions={"income_range": "all", "qualifying_children": "all"},
        layout_record_set_id=f"irs_soi.ty{source_period}.table_2_5.eitc_all_returns",
        groupby_dimension="us:statutes/26/62#adjusted_gross_income",
        groupby_value_id="total",
    )


def _soi_eitc_filing_season_agi_fact(
    *,
    measure_id: str,
    value: float,
    income_range: str,
    lower: float | None,
    upper: float | None,
    geography_level: str = "country",
    geography_id: str = "0100000US",
) -> dict[str, object]:
    source_record_id = (
        f"irs_soi.ty2024.filing_season_week47.eitc_by_agi.{income_range}.{measure_id}"
    )
    suffix = "count" if measure_id.endswith("_returns") else "amount"
    constraints: list[dict[str, object]] = []
    if lower is not None:
        constraints.append(
            {
                "variable": "adjusted_gross_income",
                "operator": ">=",
                "value": lower,
            }
        )
    if upper is not None:
        constraints.append(
            {
                "variable": "adjusted_gross_income",
                "operator": "<",
                "value": upper,
            }
        )
    return _dynamic_ledger_fact(
        source_record_id=source_record_id,
        source_name="irs_soi",
        measure_id=measure_id,
        value=value,
        period_value=2024,
        geography_level=geography_level,
        geography_id=geography_id,
        dimensions={"income_range": income_range, "filing_status": "all"},
        universe_constraints=constraints,
        layout_record_set_id=(
            f"irs_soi.ty2024.filing_season_week47.eitc_by_agi.{suffix}"
        ),
        groupby_dimension="us:statutes/26/62#adjusted_gross_income",
        groupby_value_id=income_range,
    )


def _soi_eitc_child_total_facts(
    source_period: int,
    *,
    measure_id: str,
    values: dict[str, float] | None = None,
) -> list[dict[str, object]]:
    if values is None and measure_id == "eitc_returns":
        values = {
            "no_qualifying_children": 5,
            "one_qualifying_child": 10,
            "two_qualifying_children": 15,
            "three_or_more_qualifying_children": 20,
        }
    elif values is None:
        values = {
            "no_qualifying_children": 100,
            "one_qualifying_child": 200,
            "two_qualifying_children": 300,
            "three_or_more_qualifying_children": 400,
        }
    return [
        _dynamic_ledger_fact(
            source_record_id=(
                f"irs_soi.ty{source_period}.table_2_5.eitc_by_agi_children."
                f"{child_group}.total.{measure_id}"
            ),
            source_name="irs_soi",
            measure_id=measure_id,
            value=value,
            period_value=source_period,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id=(
                f"irs_soi.ty{source_period}.table_2_5.eitc_by_agi_children."
                f"{child_group}"
            ),
            groupby_dimension="us.tax.earned_income_credit_qualifying_children",
            groupby_value_id=child_group,
        )
        for child_group, value in values.items()
    ]


def _soi_eitc_child_fact(
    source_period: int,
    *,
    source_record_id: str,
    measure_id: str,
    value: float,
    income_range: str = "25k_to_30k",
    child_group: str = "one_qualifying_child",
    lower: float | None = 25_000,
    upper: float | None = 30_000,
) -> dict[str, object]:
    constraints: list[dict[str, object]] = []
    if lower is not None:
        constraints.append(
            {
                "variable": "adjusted_gross_income",
                "operator": ">=",
                "value": lower,
            }
        )
    if upper is not None:
        constraints.append(
            {
                "variable": "adjusted_gross_income",
                "operator": "<",
                "value": upper,
            }
        )
    return _dynamic_ledger_fact(
        source_record_id=source_record_id,
        source_name="irs_soi",
        measure_id=measure_id,
        value=value,
        period_value=source_period,
        dimensions={"income_range": income_range, "filing_status": "all"},
        universe_constraints=constraints,
        layout_record_set_id=(
            f"irs_soi.ty{source_period}.table_2_5.eitc_by_agi_children.{child_group}"
        ),
        groupby_dimension="us.tax.earned_income_credit_qualifying_children",
        groupby_value_id=child_group,
    )


def _soi_taxable_interest_fact(
    source_period: int,
    *,
    source_record_id: str,
    value: float,
    income_range: str = "all",
    lower: float | None = None,
    upper: float | None = None,
    measure_id: str = "taxable_interest_amount",
    layout_record_set_id: str | None = None,
    geography_level: str = "country",
    geography_id: str = "0100000US",
    filing_status: str = "all",
) -> dict[str, object]:
    constraints: list[dict[str, object]] = []
    if lower is not None:
        constraints.append(
            {
                "variable": "adjusted_gross_income",
                "operator": ">=",
                "value": lower,
            }
        )
    if upper is not None:
        constraints.append(
            {
                "variable": "adjusted_gross_income",
                "operator": "<",
                "value": upper,
            }
        )
    return _dynamic_ledger_fact(
        source_record_id=source_record_id,
        source_name="irs_soi",
        measure_id=measure_id,
        value=value,
        period_value=source_period,
        geography_level=geography_level,
        geography_id=geography_id,
        dimensions={"income_range": income_range, "filing_status": filing_status},
        universe_constraints=constraints,
        layout_record_set_id=layout_record_set_id
        or f"irs_soi.ty{source_period}.historic_table_2.us",
        groupby_dimension="us:statutes/26/62#adjusted_gross_income",
        groupby_value_id=income_range,
    )


def _soi_capital_gains_fact(
    source_period: int,
    *,
    source_record_id: str,
    value: float,
    measure_id: str = "net_capital_gains_amount",
    geography_level: str = "country",
    geography_id: str = "0100000US",
    layout_record_set_id: str | None = None,
) -> dict[str, object]:
    return _dynamic_ledger_fact(
        source_record_id=source_record_id,
        source_name="irs_soi",
        measure_id=measure_id,
        value=value,
        period_value=source_period,
        geography_level=geography_level,
        geography_id=geography_id,
        dimensions={"income_range": "all", "filing_status": "all"},
        layout_record_set_id=layout_record_set_id
        or f"irs_soi.ty{source_period}.historic_table_2.us",
        groupby_dimension="us:statutes/26/62#adjusted_gross_income",
        groupby_value_id="all",
    )


def _soi_congressional_district_fact(
    measure_id: str,
    value: float,
    *,
    groupby_value_id: str = "al_01",
    geography_level: str = "congressional_district",
    geography_id: str = "5001700US0101",
    dimensions: dict[str, object] | None = None,
) -> dict[str, object]:
    fact_dimensions = {"income_range": "all", "filing_status": "all"}
    if dimensions:
        fact_dimensions.update(dimensions)
    return _dynamic_ledger_fact(
        source_record_id=(
            "irs_soi.ty2023.congressional_district_2022.all_returns."
            f"{groupby_value_id}.{measure_id}"
        ),
        source_name="irs_soi",
        measure_id=measure_id,
        value=value,
        period_value=2023,
        geography_level=geography_level,
        geography_id=geography_id,
        dimensions=fact_dimensions,
        layout_record_set_id="irs_soi.ty2023.congressional_district_2022.all_returns",
        groupby_dimension="irs_soi.congressional_district",
        groupby_value_id=groupby_value_id,
    )


def _census_acs_population_age_fact(
    *,
    source_record_id: str,
    value: float,
    geography_level: str = "country",
    geography_id: str = "0100000US",
    layout_record_set_id: str = "census_acs.acs1_2024.s0101.national_age",
) -> dict[str, object]:
    return _dynamic_ledger_fact(
        source_record_id=source_record_id,
        source_name="census_acs",
        measure_id="population",
        value=value,
        period_value=2024,
        geography_level=geography_level,
        geography_id=geography_id,
        dimensions={"age": "age_0_to_4"},
        universe_constraints=[
            {
                "variable": "age",
                "operator": ">=",
                "value": 0,
            },
            {
                "variable": "age",
                "operator": "<",
                "value": 5,
            },
        ],
        layout_record_set_id=layout_record_set_id,
        groupby_dimension="age",
        groupby_value_id="age_0_to_4",
    )


def _census_acs_congressional_district_age_fact() -> dict[str, object]:
    return _census_acs_population_age_fact(
        source_record_id=(
            "census_acs.acs1_2024.s0101.congressional_district_age."
            "0101.age_0_to_4.population"
        ),
        value=42_000,
        geography_level="congressional_district",
        geography_id="5001900US0101",
        layout_record_set_id=(
            "census_acs.acs1_2024.s0101.congressional_district_age.0101"
        ),
    )


def _soi_income_tax_fact(source_period: int, *, value: float) -> dict[str, object]:
    source_record_id = (
        f"irs_soi.ty{source_period}.table_3_3.us.all.income_tax_liability_amount"
    )
    return {
        "label": "Income tax liability",
        "aggregate_fact_key": (
            f"ledger.aggregate_fact.v2:income-tax-liability-{source_period}"
        ),
        "semantic_fact_key": (
            f"ledger.semantic_fact.v2:income-tax-liability-{source_period}"
        ),
        "legacy_fact_key": f"ledger.fact.v1:income-tax-liability-{source_period}",
        "lineage": {"source_record_id": source_record_id},
        "value": value,
        "period": {"type": "tax_year", "value": source_period},
        "entity": {"name": "tax_unit"},
        "aggregation": {"method": "sum"},
        "geography": {
            "level": "country",
            "id": "0100000US",
            "name": "United States",
        },
        "dimensions": {"income_range": "all", "filing_status": "all"},
        "dimension_labels": {
            "adjusted_gross_income": "Adjusted gross income",
            "filing_status": "Filing status",
            "income_range": "Income range",
        },
        "dimension_value_labels": {
            "adjusted_gross_income": {"all": "All adjusted gross income"},
            "filing_status": {"all": "All filing statuses"},
            "income_range": {"all": "All income ranges"},
        },
        "universe_constraints": {"constraints": []},
        "layout": {
            "record_set_id": f"irs_soi.ty{source_period}.table_3_3",
            "groupby_dimension": "adjusted_gross_income",
            "groupby_dimension_label": "Adjusted gross income",
            "groupby_value_id": "all",
            "groupby_value_label": "All adjusted gross income",
            "measure_id": "income_tax_liability_amount",
        },
        "observed_measure": {
            "source_name": "irs_soi",
            "source_table": "Publication 1304 Table 3.3",
            "source_measure_id": "income_tax_liability_amount",
            "source_concept": "irs_soi.income_tax_liability_amount",
            "unit": "usd",
        },
        "source": {
            "source_name": "irs_soi",
            "source_table": "Publication 1304 Table 3.3",
            "source_file": f"{str(source_period)[-2:]}in33ar.xls",
            "vintage": f"tax_year_{source_period}",
            "url": f"https://www.irs.gov/pub/irs-soi/{str(source_period)[-2:]}in33ar.xls",
        },
    }


def _cbo_income_tax_fact(
    source_period: int,
    *,
    value: float,
    measure_id: str = "actual_amount",
) -> dict[str, object]:
    source_record_id = (
        f"cbo.fy{source_period}.revenues.individual_income_taxes.{measure_id}"
    )
    return {
        "label": "Individual income tax receipts",
        "aggregate_fact_key": f"ledger.aggregate_fact.v2:cbo-income-tax-{source_period}",
        "semantic_fact_key": f"ledger.semantic_fact.v2:cbo-income-tax-{source_period}",
        "legacy_fact_key": f"ledger.fact.v1:cbo-income-tax-{source_period}",
        "lineage": {"source_record_id": source_record_id},
        "value": value,
        "period": {"type": "fiscal_year", "value": source_period},
        "entity": {"name": "household"},
        "aggregation": {"method": "sum"},
        "geography": {
            "level": "country",
            "id": "0100000US",
            "name": "United States",
        },
        "dimensions": {},
        "dimension_labels": {"revenue_source": "Revenue source"},
        "dimension_value_labels": {
            "revenue_source": {"individual_income_taxes": "Individual income taxes"}
        },
        "universe_constraints": {"constraints": []},
        "layout": {
            "record_set_id": f"cbo.fy{source_period}.revenues",
            "groupby_dimension": "revenue_source",
            "groupby_dimension_label": "Revenue source",
            "groupby_value_id": "individual_income_taxes",
            "groupby_value_label": "Individual income taxes",
            "measure_id": measure_id,
        },
        "observed_measure": {
            "source_name": "cbo",
            "source_table": "Historical Budget Data",
            "source_measure_id": measure_id,
            "source_concept": "cbo.individual_income_tax_receipts",
            "unit": "usd",
        },
        "source": {
            "source_name": "cbo",
            "source_table": "Historical Budget Data",
            "source_file": "revenue.xlsx",
            "vintage": f"fiscal_year_{source_period}",
            "url": "https://www.cbo.gov/data/budget-economic-data",
        },
    }


def _cms_medicaid_enrollment_fact(
    source_period: str,
    *,
    value: float,
    measure_id: str = "total_medicaid_chip_enrollment",
    geography_level: str = "country",
    geography_id: str = "0100000US",
    geography_slug: str = "us",
) -> dict[str, object]:
    normalized_period = source_period.replace("-", "_")
    source_record_id = (
        f"cms_medicaid.month{normalized_period}.{geography_slug}.{measure_id}"
    )
    return {
        "label": f"Test label for {source_record_id}",
        "aggregate_fact_key": (
            f"ledger.aggregate_fact.v2:cms-medicaid-{normalized_period}"
        ),
        "semantic_fact_key": (
            f"ledger.semantic_fact.v2:cms-medicaid-{normalized_period}"
        ),
        "legacy_fact_key": f"ledger.fact.v1:cms-medicaid-{normalized_period}",
        "lineage": {"source_record_id": source_record_id},
        "value": value,
        "period": {"type": "month", "value": source_period},
        "entity": {"name": "person"},
        "aggregation": {"method": "sum"},
        "geography": {
            "level": geography_level,
            "id": geography_id,
            "name": _fixture_geography_name(geography_id),
        },
        "dimensions": {},
        "dimension_labels": {"program": "Program"},
        "dimension_value_labels": {
            "program": {measure_id: f"Test program {measure_id}"}
        },
        "universe_constraints": {"constraints": []},
        "layout": {
            "record_set_id": f"cms_medicaid.month{normalized_period}",
            "groupby_dimension": "program",
            "groupby_dimension_label": "Program",
            "groupby_value_id": measure_id,
            "groupby_value_label": f"Test program {measure_id}",
            "measure_id": measure_id,
        },
        "observed_measure": {
            "source_name": "cms_medicaid",
            "source_table": "Medicaid and CHIP enrollment",
            "source_measure_id": measure_id,
            "source_concept": f"cms.{measure_id}",
            "unit": "people",
        },
        "source": {
            "source_name": "cms_medicaid",
            "source_table": "Medicaid and CHIP enrollment",
            "source_file": f"enrollment_{normalized_period}.csv",
            "vintage": f"month_{normalized_period}",
            "url": "https://data.medicaid.gov/",
        },
    }


def _cms_state_enrollment_fact(
    source_period: str,
    *,
    state: str,
    state_fips: str,
    value: float,
    measure_id: str = "total_chip_enrollment",
) -> dict[str, object]:
    """A CMS state-enrollment fact in the pinned feed's id and layout format.

    The pinned feed's ids carry a ``state_enrollment`` record-set token and
    group by state, e.g. ``cms_medicaid.month2024_12.state_enrollment.ca.
    total_chip_enrollment``; ``_cms_medicaid_enrollment_fact`` builds the
    older ``cms_medicaid.month2024_12.ca.<measure>`` form.
    """

    normalized_period = source_period.replace("-", "_")
    record_set_id = f"cms_medicaid.month{normalized_period}.state_enrollment"
    source_record_id = f"{record_set_id}.{state}.{measure_id}"
    fact_id = source_record_id.replace(".", "_")
    return {
        "label": f"Test label for {source_record_id}",
        "aggregate_fact_key": f"ledger.aggregate_fact.v2:{fact_id}",
        "semantic_fact_key": f"ledger.semantic_fact.v2:{fact_id}",
        "legacy_fact_key": f"ledger.fact.v1:{fact_id}",
        "lineage": {"source_record_id": source_record_id},
        "value": value,
        "period": {"type": "month", "value": source_period},
        "entity": {"name": "person", "role": "medicaid_or_chip_enrollee"},
        "aggregation": {"method": "sum"},
        "geography": {
            "level": "state",
            "id": f"0400000US{state_fips}",
            "name": f"Test state {state}",
        },
        "dimensions": {},
        "dimension_labels": {"cms_medicaid.state_abbreviation": "State"},
        "dimension_value_labels": {
            "cms_medicaid.state_abbreviation": {state: f"Test state {state}"}
        },
        "universe_constraints": {"constraints": []},
        "layout": {
            "record_set_id": record_set_id,
            "groupby_dimension": "cms_medicaid.state_abbreviation",
            "groupby_dimension_label": "State",
            "groupby_value_id": state,
            "groupby_value_label": f"Test state {state}",
            "measure_id": measure_id,
        },
        "observed_measure": {
            "source_name": "cms_medicaid",
            "source_table": "Medicaid and CHIP enrollment",
            "source_measure_id": measure_id,
            "source_concept": f"cms_medicaid.{measure_id}",
            "unit": "count",
        },
        "source": {
            "source_name": "cms_medicaid",
            "source_table": "Medicaid and CHIP enrollment",
            "vintage": "april_2026_release",
            "url": "https://data.medicaid.gov/",
        },
    }


#: The contract of each Historic Table 2 state record set, which names its
#: table and not its state.
_SOI_HISTORIC_TABLE_2_STATE_SPECS = {
    "state_agi": "state_agi_counts_and_amounts",
    "state_broad": "state_broad_totals",
    "state_eitc": "state_eitc",
}


def soi_record_set_spec_id(record_set_id: str) -> str:
    """The contract id that the pinned feed gives an IRS SOI record set.

    The feed records it in ``layout.record_set_spec_id``: the record set id
    without its tax year, with a version, so
    ``irs_soi.ty2022.congressional_district_2022.all_returns`` reads
    ``irs_soi.congressional_district_2022.all_returns.v1``. A Historic Table
    2 state record set names its table, not its state:
    ``irs_soi.ty2022.historic_table_2.state_broad.ca`` reads
    ``irs_soi.historic_table_2.state_broad_totals.v1``. The compile reads the
    id to place an SOI row on its surface
    (``target_nesting.is_state_surface_spec`` and ``is_cd_file_spec``).
    """

    parts = [
        part for part in record_set_id.split(".") if not re.fullmatch(r"ty\d{4}", part)
    ]
    if (
        parts[:2] == ["irs_soi", "historic_table_2"]
        and len(parts) > 2
        and parts[2] in _SOI_HISTORIC_TABLE_2_STATE_SPECS
    ):
        parts = [*parts[:2], _SOI_HISTORIC_TABLE_2_STATE_SPECS[parts[2]]]
    return ".".join([*parts, "v1"])


#: The publisher concept that the pinned feed gives an IRS SOI measure, where
#: it is not the measure id (``observed_measure.source_concept``). The
#: compile reads it to check a declared pair (``us/cross_grain_declarations.json``).
_SOI_FEED_CONCEPTS = {
    "taxable_interest_amount": "irs_soi.taxable_interest",
    "taxable_interest_returns": "irs_soi.returns_with_taxable_interest",
    # Historic Table 2 and the district file count Form 1040 line 7, gain or
    # loss; Table 1.4 counts the Schedule D taxable net gain.
    "net_capital_gains_amount": "irs_soi.form_1040_capital_gain_or_loss",
    "net_capital_gains_returns": "irs_soi.returns_with_form_1040_capital_gain_or_loss",
}
_SOI_TABLE_1_4_FEED_CONCEPTS = {
    "net_capital_gains_amount": "irs_soi.taxable_net_capital_gains",
    "net_capital_gains_returns": "irs_soi.returns_with_taxable_net_capital_gains",
}


def soi_feed_concept(measure_id: str, record_set_id: str) -> str:
    """The publisher concept of an IRS SOI fact, as the pinned feed gives it."""

    if ".table_1_4" in record_set_id and measure_id in _SOI_TABLE_1_4_FEED_CONCEPTS:
        return _SOI_TABLE_1_4_FEED_CONCEPTS[measure_id]
    return _SOI_FEED_CONCEPTS.get(measure_id, measure_id)


def _dynamic_ledger_fact(
    *,
    source_record_id: str,
    source_name: str,
    measure_id: str,
    value: float,
    period_value: int | str = 2024,
    geography_level: str = "country",
    geography_id: str = "0100000US",
    groupby_dimension: str = "",
    groupby_value_id: str = "all",
    layout_record_set_id: str | None = None,
    layout_record_set_spec_id: str | None = None,
    dimensions: dict[str, object] | None = None,
    universe_constraints: list[dict[str, object]] | None = None,
    source_concept: str | None = None,
) -> dict[str, object]:
    """A Ledger fact as the pinned feed gives it.

    An IRS SOI fact names the contract of its record set, as every SOI fact of
    the feed does (:func:`soi_record_set_spec_id`), unless
    ``layout_record_set_spec_id`` names another, and the publisher concept of
    its measure (:func:`soi_feed_concept`), unless ``source_concept`` names
    another.
    """

    fact_id = _fact_id(source_record_id, period_value)
    record_set_id = layout_record_set_id or f"{source_name}.record_set"
    if layout_record_set_spec_id is None and source_name == "irs_soi":
        layout_record_set_spec_id = soi_record_set_spec_id(record_set_id)
    if source_concept is None:
        source_concept = (
            soi_feed_concept(measure_id, record_set_id)
            if source_name == "irs_soi"
            else measure_id
        )
    spec_layout = (
        {}
        if layout_record_set_spec_id is None
        else {"record_set_spec_id": layout_record_set_spec_id}
    )
    fact_dimensions = dict(dimensions or {})
    hierarchy_dimensions = dict(fact_dimensions)
    if groupby_dimension and groupby_value_id:
        hierarchy_dimensions.setdefault(groupby_dimension, groupby_value_id)
    dimension_labels = {
        dimension_id: f"Test dimension {dimension_id}"
        for dimension_id in hierarchy_dimensions
    }
    dimension_value_labels = {
        dimension_id: {
            str(dimension_value): (f"Test value {dimension_id}={dimension_value}")
        }
        for dimension_id, dimension_value in hierarchy_dimensions.items()
    }
    return {
        "label": f"Test label for {source_record_id}",
        "aggregate_fact_key": f"ledger.aggregate_fact.v2:{fact_id}",
        "semantic_fact_key": f"ledger.semantic_fact.v2:{fact_id}",
        "legacy_fact_key": f"ledger.fact.v1:{fact_id}",
        "lineage": {"source_record_id": source_record_id},
        "value": value,
        "period": {"type": "calendar_year", "value": period_value},
        "entity": {"name": "person"},
        "aggregation": {"method": "sum"},
        "geography": {
            "level": geography_level,
            "id": geography_id,
            "name": _fixture_geography_name(geography_id),
        },
        "dimensions": fact_dimensions,
        "dimension_labels": dimension_labels,
        "dimension_value_labels": dimension_value_labels,
        "universe_constraints": {"constraints": list(universe_constraints or [])},
        "layout": {
            "record_set_id": record_set_id,
            **spec_layout,
            "groupby_dimension": groupby_dimension,
            "groupby_dimension_label": (dimension_labels.get(groupby_dimension, "")),
            "groupby_value_id": groupby_value_id,
            "groupby_value_label": (
                dimension_value_labels.get(groupby_dimension, {}).get(
                    groupby_value_id,
                    "",
                )
            ),
            "measure_id": measure_id,
        },
        "observed_measure": {
            "source_name": source_name,
            "source_table": f"{source_name} table",
            "source_measure_id": measure_id,
            "source_concept": source_concept,
            "unit": "usd",
        },
        "source": {
            "source_name": source_name,
            "source_table": f"{source_name} table",
            "vintage": str(period_value),
            "url": f"https://example.org/{fact_id}",
        },
    }


def _fact_id(name: str, period: object) -> str:
    slug = (
        str(name)
        .replace("/", "_")
        .replace(" ", "_")
        .replace("$", "")
        .replace("+", "plus")
        .replace("-", "minus")
        .replace(".", "_")
    )
    digest = sha256(f"{name}@{period}".encode()).hexdigest()[:12]
    return f"{slug[:72]}_{digest}_{period}"


def reference_source_record_id(reference) -> str:
    return (
        reference.ledger_source_record_id
        or f"source.record:{_fact_id(reference.name, reference.period)}"
    )


def complete_coverage_targets() -> list[dict[str, object]]:
    return [
        federal_income_tax_total_row(),
        *complete_agi_distribution_rows(),
        *complete_state_agi_top_tail_rows(),
        *complete_income_source_rows(),
        *complete_deduction_amount_rows(),
        *complete_program_rows(),
        *complete_state_income_tax_rows(45),
        *complete_snap_state_rows(),
        *complete_population_age_rows(),
        *complete_jct_rows(),
    ]


def complete_state_agi_top_tail_rows() -> list[dict[str, object]]:
    """$1M+ AGI and return-count state band rows for all 51 states (#940)."""
    rows = []
    for state_fips, postal in US_STATE_FIPS_TO_POSTAL.items():
        for measure in ("adjusted_gross_income", "return_count"):
            name = (
                f"irs_soi.ty2023.historic_table_2.state_agi.{postal.lower()}."
                f"1m_plus.{measure}"
            )
            rows.append(
                {
                    "name": name,
                    "measure": name,
                    "family": "irs_soi",
                    "metadata": {
                        "requires_state_agi_band_rebase": "true",
                        "source_measure_id": measure,
                        "state_fips": state_fips,
                        "agi_lower_bound": "1000000.0",
                        "agi_upper_bound": "inf",
                    },
                }
            )
    return rows


def federal_income_tax_total_row() -> dict[str, object]:
    return {
        "name": "irs_soi.ty2023.table_3_3.us.all.income_tax_liability_amount",
        "measure": "irs_soi.ty2023.table_3_3.us.all.income_tax_liability_amount",
        "family": "irs_soi",
        "metadata": {"target_role": "federal_income_tax_total"},
    }


def complete_agi_distribution_rows() -> list[dict[str, object]]:
    return [
        {
            "name": f"irs_soi.cy2024.table_1_1.agi_bin_{i}.adjusted_gross_income",
            "measure": f"irs_soi.cy2024.table_1_1.agi_bin_{i}.adjusted_gross_income",
            "family": "irs_soi",
        }
        for i in range(20)
    ]


def complete_income_source_rows() -> list[dict[str, object]]:
    source_measures = [
        "wages_salaries_amount",
        "schedule_c_income_amount",
        "partnership_scorp_income_amount",
        "net_capital_gains_amount",
        "ordinary_dividends_amount",
        "taxable_interest_amount",
        "taxable_pension_income_amount",
        "taxable_social_security_amount",
    ]
    return [
        {
            "name": f"irs_soi.cy2024.table_1_1.agi_bin_{i}.{measure}",
            "measure": f"irs_soi.cy2024.table_1_1.agi_bin_{i}.{measure}",
            "family": "irs_soi",
        }
        for measure in source_measures
        for i in range(100)
    ]


def complete_deduction_amount_rows() -> list[dict[str, object]]:
    return [
        {
            "name": f"irs_soi.ty2024.deductions.us.all.{role}",
            "measure": f"irs_soi.ty2024.deductions.us.all.{role}",
            "family": "irs_soi",
            "metadata": {"target_role": role},
        }
        for role in REFERENCE_DEDUCTION_TARGET_ROLES
    ]


def complete_program_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for role in REFERENCE_PROGRAM_TARGET_ROLES:
        if role == "federal_income_tax_total":
            continue
        if role == "ctc_total":
            for record_set, measure in (
                ("irs_soi.ty2023.table_1_3.filing_status_ctc_amount", "ctc_amount"),
                ("irs_soi.ty2023.table_1_3.filing_status_ctc_returns", "ctc_claims"),
            ):
                for status in (
                    "single",
                    "head_of_household",
                    "married_filing_separately",
                    "married_filing_jointly_surviving_spouse",
                ):
                    rows.append(
                        {
                            "name": f"{record_set}.{status}.{measure}",
                            "measure": f"{record_set}.{status}.{measure}",
                            "family": "irs_soi",
                            "metadata": {
                                "target_role": "soi_fiscal_distribution",
                                "source_measure_id": measure,
                                "ledger_layout_record_set_id": record_set,
                                "ledger_geography_level": "country",
                                "filing_status": status,
                            },
                        }
                    )
            continue
        if role.startswith("ssa_") or role in {
            "social_security_total",
            "ssi_total",
        }:
            family = "ssa"
        elif role == "snap_total":
            family = "usda_snap"
        elif role in {"eitc_total", "refundable_ctc_total", "ctc_total"}:
            family = "irs_soi"
        elif role == "unemployment_compensation_total":
            family = "irs_soi"
        elif role in {"aca_spending", "aca_enrollment"}:
            family = "cms_aca"
        elif role in {
            "chip_enrollment",
            "medicaid_enrollment",
            "medicaid_chip_enrollment",
        }:
            family = "cms_medicaid"
        elif role == "medicare_part_b_premium_total":
            family = "cms_medicare"
        else:
            family = "ledger"
        rows.append(
            {
                "name": f"{family}.cy2024.{role}",
                "measure": f"{family}.cy2024.{role}",
                "family": family,
                "metadata": {"target_role": role},
            }
        )
    return rows


def complete_state_income_tax_rows(count: int) -> list[dict[str, object]]:
    return [
        {
            "name": f"census_stc.cy2024.state_{i:02d}.individual_income_tax.collections",
            "measure": f"census_stc.cy2024.state_{i:02d}.individual_income_tax.collections",
            "family": "state_income_tax",
            "metadata": {"target_role": "state_income_tax"},
        }
        for i in range(count)
    ]


def complete_snap_state_rows(count: int = 51) -> list[dict[str, object]]:
    # 50 states + DC; state_fips presence is what the snap_state_benefits
    # requirement demands (microcosm #255/#256).
    return [
        {
            "name": f"usda_snap.fy2024.state_benefits.state_{i:02d}.total_benefits",
            "measure": (
                f"usda_snap.fy2024.state_benefits.state_{i:02d}.total_benefits"
            ),
            "family": "usda_snap",
            "metadata": {"target_role": "snap_total", "state_fips": f"{i + 1:02d}"},
        }
        for i in range(count)
    ]


def complete_population_age_rows() -> list[dict[str, object]]:
    national = [
        {
            "name": (
                "census_pep.cy2024.national_resident_population_age."
                f"{age_group}.population"
            ),
            "measure": (
                "census_pep.cy2024.national_resident_population_age."
                f"{age_group}.population"
            ),
            "family": "census_population",
            "metadata": {
                "target_role": "population_age",
                "geography_scope": "national",
            },
        }
        for age_group in CENSUS_PEP_AGE_GROUPS
    ]
    state = [
        {
            "name": (
                "census_pep.v2024.cy2024.state_resident_population."
                f"{state_fips:02d}.{age_group}.population"
            ),
            "measure": (
                "census_pep.v2024.cy2024.state_resident_population."
                f"{state_fips:02d}.{age_group}.population"
            ),
            "family": "census_population",
            "metadata": {
                "target_role": "population_age",
                "geography_scope": "state",
            },
        }
        for state_fips in range(1, 52)
        for age_group in CENSUS_PEP_AGE_GROUPS
    ]
    return [*national, *state]


def complete_jct_rows() -> list[dict[str, object]]:
    return [
        {
            "name": spec.target_name,
            "measure": spec.target_name,
            "family": "jct",
            "kind": spec.kind,
            "output_variable": spec.output_variable,
            "matrix_row": spec.matrix_row,
            "neutralized_variable": spec.neutralized_variable,
        }
        for spec in US_JCT_TAX_EXPENDITURE_REFORMS
    ]


# ---------------------------------------------------------------------------
# Opt-in period aging for US dollar targets (PolicyEngine/microcosm#116, #212).
# ---------------------------------------------------------------------------


def _cbo_income_source_projection_fact(
    source_period: int,
    income_source: str,
    *,
    value: float,
) -> dict[str, object]:
    """A CBO revenue-projection income-by-source fact for one year/series.

    Mirrors the real Ledger consumer-fact shape for
    ``cbo.revenue_projection.tyYYYY.income_by_source.<series>.projected_amount``
    (CBO February 2026 Revenue Projections, sheet 3.Individual Income Tax
    Details), which supplies the aging growth ratios.
    """
    source_record_id = (
        f"cbo.revenue_projection.ty{source_period}.income_by_source."
        f"{income_source}.projected_amount"
    )
    return {
        "label": f"Test CBO projection for {income_source}",
        "assertion": "source_projection",
        "aggregate_fact_key": (
            f"ledger.aggregate_fact.v2:cbo-proj-{income_source}-{source_period}"
        ),
        "semantic_fact_key": (
            f"ledger.semantic_fact.v2:cbo-proj-{income_source}-{source_period}"
        ),
        "legacy_fact_key": f"ledger.fact.v1:cbo-proj-{income_source}-{source_period}",
        "lineage": {"source_record_id": source_record_id},
        "value": value,
        "period": {"type": "tax_year", "value": source_period},
        "entity": {"name": "tax_unit", "role": "filing_unit"},
        "aggregation": {"method": "sum"},
        "geography": {
            "level": "country",
            "id": "0100000US",
            "name": "United States",
            "vintage": "current",
        },
        "dimensions": {},
        "dimension_labels": {"cbo.income_source": "Income source"},
        "dimension_value_labels": {
            "cbo.income_source": {income_source: f"Test income source {income_source}"}
        },
        "universe_constraints": {"constraints": []},
        "layout": {
            "record_set_id": (
                f"cbo.revenue_projection.ty{source_period}.income_by_source."
                f"{income_source}"
            ),
            "groupby_dimension": "cbo.income_source",
            "groupby_dimension_label": "Income source",
            "groupby_value_id": income_source,
            "groupby_value_label": f"Test income source {income_source}",
            "measure_id": "projected_amount",
        },
        "observed_measure": {
            "source_name": "cbo",
            "source_table": "Revenue Projections, by Category, February 2026",
            "source_measure_id": "projected_amount",
            # Each series is its own concept on the feed
            # (``cbo.<series>``), so two series are two quantities.
            "source_concept": f"cbo.{income_source}",
            "unit": "usd",
        },
        "source": {
            "source_name": "cbo",
            "source_table": "Revenue Projections, by Category, February 2026",
            "source_file": "cbo_revenue_projections_income_by_source_2026_02.csv",
            "vintage": "cbo_2026_02_baseline",
            "url": "https://www.cbo.gov/data/budget-economic-data",
        },
    }


def _aged_spec_by_source_record_id(registry, source_record_id):
    return {spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs}[
        source_record_id
    ]


def _soi_national_actual_fact(source_period: int, *, value: float) -> dict[str, object]:
    source_record_id = f"irs_soi.ty{source_period}.table_1_1.all.adjusted_gross_income"
    return {
        "aggregate_fact_key": f"ledger.aggregate_fact.v2:soi-nat-{source_period}",
        "value": value,
        "period": {"type": "tax_year", "value": source_period},
        "geography": {"level": "country", "id": "0100000US"},
        "entity": {"name": "tax_unit", "role": "filing_unit"},
        "aggregation": {"method": "sum"},
        "observed_measure": {
            "source_name": "irs_soi",
            "source_measure_id": "adjusted_gross_income",
            "unit": "usd",
        },
        "source": {"source_name": "irs_soi"},
        "lineage": {"source_record_id": source_record_id},
        "layout": {
            "record_set_id": f"irs_soi.ty{source_period}.table_1_1",
            "groupby_value_id": "all",
            "measure_id": "adjusted_gross_income",
        },
    }


def _cms_aptc_recipients_fact(
    *,
    st: str,
    fips: str,
    value: float,
    period_value: int | str = 2024,
    period_type: str = "calendar_year",
    record_set_id: str = "cms_aca.oep2024.state_marketplace",
    unit: str = "count",
) -> dict[str, object]:
    fact = _dynamic_ledger_fact(
        source_record_id=f"{record_set_id}.{st}.aptc_recipients",
        source_name="cms_aca",
        measure_id="aptc_recipients",
        value=value,
        period_value=period_value,
        geography_level="state",
        geography_id=f"0400000US{fips}",
        groupby_value_id=st,
        layout_record_set_id=record_set_id,
    )
    fact["period"] = {"type": period_type, "value": period_value}
    fact["observed_measure"]["unit"] = unit
    return fact


def _cms_avg_monthly_fact(
    *,
    st: str,
    fips: str,
    value: object,
    period_value: int | str = 2024,
    period_type: str = "calendar_year",
    record_set_id: str = "cms_aca.oep2024.state_marketplace",
    unit: str = "usd",
    aggregation_method: str = "mean",
    assertion: str = "observation",
) -> dict[str, object]:
    fact = _dynamic_ledger_fact(
        source_record_id=f"{record_set_id}.{st}.average_monthly_aptc",
        source_name="cms_aca",
        measure_id="average_monthly_aptc",
        value=0.0,
        period_value=period_value,
        geography_level="state",
        geography_id=f"0400000US{fips}",
        groupby_value_id=st,
        layout_record_set_id=record_set_id,
    )
    fact["value"] = value
    fact["period"] = {"type": period_type, "value": period_value}
    fact["assertion"] = assertion
    fact["aggregation"] = {"method": aggregation_method}
    fact["observed_measure"]["unit"] = unit
    return fact


def _cms_marketplace_enrollment_fact(
    *,
    st: str,
    fips: str,
    value: float,
    record_set_id: str = "cms_aca.oep2024.state_marketplace",
) -> dict[str, object]:
    """One state's CMS 2024 Marketplace plan selections, which the compile
    binds as an ``aca_enrollment`` row."""

    fact = _dynamic_ledger_fact(
        source_record_id=f"{record_set_id}.{st}.marketplace_enrollment",
        source_name="cms_aca",
        measure_id="marketplace_enrollment",
        value=value,
        geography_level="state",
        geography_id=f"0400000US{fips}",
        groupby_value_id=st,
        layout_record_set_id=record_set_id,
    )
    fact["period"] = {"type": "calendar_year", "value": 2024}
    fact["observed_measure"]["unit"] = "count"
    return fact


__all__ = [name for name in globals() if not name.startswith("__")]
