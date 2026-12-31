"""Tests split from packages/microcosm-build/tests/test_us_fiscal_targets.py."""

# ruff: noqa: F403, F405
import collections
import dataclasses

import numpy as np

from microcosm.build.cross_grain import (
    CONTROL_KEY,
    FACTOR_KEY,
    PARENT_KEY,
    VALUE_BEFORE_KEY,
)
from microcosm.build.ledger_cells import (
    LedgerCellConflictError,
    LedgerRowConflictError,
)
from microcosm.build.target_invariants import TargetInvariantError
from microcosm.build.us_runtime import (
    SOI_CONGRESSIONAL_DISTRICT_RECORD_SET_ID,
    congressional_district_vintage,
    source_vintage,
    target_loss_weights,
)
from microcosm.build.us_runtime.ledger_filter_rules import us_target_quantity
from test_support.microcosm_build.us_fiscal_targets import *
from test_support.microcosm_build.us_restamp_register_c5e5bf8 import (
    REVIEWED_AT_C5E5BF8,
)


@pytest.fixture
def reviewed_restamps(monkeypatch):
    """The restamp register last reviewed (against c5e5bf8), in force.

    The feed re-pin to Chronicle 13294b93 emptied the register in production
    (microcosm#1760); these tests exercise the machinery on restamped facts.
    """

    monkeypatch.setattr(
        source_vintage, "US_RESTAMPED_SOURCE_PACKAGES", REVIEWED_AT_C5E5BF8
    )


@pytest.fixture
def no_deferred_district_measures(monkeypatch):
    """The source-column guard on its own.

    Since the feed re-pin the compile defers the district PTC measures it
    reads (microcosm#1760), which would hide the guard. It deferred the
    district SALT measures too until microcosm#1731.
    """

    monkeypatch.setattr(
        fiscal_targets, "US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES", {}
    )


@pytest.fixture
def filing_season_as_a_full_year(monkeypatch):
    """The EITC uprating with a newer total, which only the filing-season rows
    give.

    They count a part of a year, so the packaged register drops them (fix 3
    of microcosm#1760); these tests read them as a newer full-year total.
    """

    monkeypatch.setattr(fiscal_targets, "US_FISCAL_TARGET_PARTIAL_YEAR_RECORD_SETS", {})


def test_packaged_us_fiscal_resources_are_value_free() -> None:
    resource = files("microcosm.build.us").joinpath("fiscal_target_references.json")
    payload = json.loads(resource.read_text())

    assert "target_specs" not in payload
    assert "target_references" in payload
    assert payload["allowed_value_operations"] == ["identity"]
    for reference in payload["target_references"]:
        assert "value" not in reference
        assert "source" not in reference
        assert reference["value_operation"] == "identity"
        assert reference.get("ledger_source_record_id") or reference.get(
            "ledger_selector"
        )
        metadata = reference.get("metadata") or {}
        assert "reference_url" not in metadata
        assert "uprating_factor" not in metadata


def test_legacy_us_fiscal_value_manifest_is_not_packaged() -> None:
    resource = files("microcosm.build.us").joinpath("fiscal_targets.json")
    assert not resource.is_file()


def test_us_fiscal_target_references_are_declared_registry() -> None:
    assert len(US_FISCAL_TARGET_REFERENCES) == len(
        REFERENCE_JCT_TAX_EXPENDITURE_TARGETS
    )
    assert {reference.family for reference in US_FISCAL_TARGET_REFERENCES} == {"jct"}
    assert len(US_SOI_FISCAL_TARGET_REFERENCES) == 0
    assert len(US_STATE_INCOME_TAX_TARGET_REFERENCES) == 0
    assert len(US_JCT_TAX_EXPENDITURE_TARGET_REFERENCES) == len(
        REFERENCE_JCT_TAX_EXPENDITURE_TARGETS
    )
    for reference in US_FISCAL_TARGET_REFERENCES:
        assert reference.value_operation == "identity"
        assert reference.ledger_source_record_id or reference.ledger_selector
        assert reference.hierarchy is not None
        assert reference.hierarchy.target_label


def test_us_fiscal_references_compile_against_external_ledger_facts() -> None:
    facts = [
        _ledger_fact_for_reference(reference, value=index + 1)
        for index, reference in enumerate(US_FISCAL_TARGET_REFERENCES)
    ]

    registry = compile_us_fiscal_target_registry(
        facts, allow_unaged_dollar_targets=True
    )

    assert len(registry) == len(US_FISCAL_TARGET_REFERENCES)
    for index, spec in enumerate(registry.specs):
        assert spec.value == index + 1
        assert spec.metadata["ledger_source"] == "policyengine-ledger-data"
        assert spec.metadata["ledger_value_operation"] == "identity"
        assert spec.metadata["ledger_source_record_id"] == reference_source_record_id(
            US_FISCAL_TARGET_REFERENCES[index]
        )


def test_us_fiscal_reference_selectors_are_unique_on_synthetic_fact_surface() -> None:
    facts = [
        _ledger_fact_for_reference(reference, value=index + 1)
        for index, reference in enumerate(US_FISCAL_TARGET_REFERENCES)
    ]

    compile_us_fiscal_target_registry(facts, allow_unaged_dollar_targets=True)


#: Hawaii's two districts, one to one from the old plan to the current one.
#: A compile with district rows needs a crosswalk: it names the districts of
#: each state, which the district rows of a state nest in (microcosm#1760).
_HI_CROSSWALK = [
    {
        "source_geography_id": f"5001700US150{number}",
        "target_geography_id": f"5001900US150{number}",
        "weight": 1.0,
    }
    for number in (1, 2)
]


def _hawaii_district_file_rows(
    measure_id: str,
    first: float,
    second: float,
    *,
    source_column_id: str | None = None,
    dimensions: dict[str, object] | None = None,
) -> list[dict[str, object]]:
    """The district file's rows of one measure in Hawaii: its two districts
    and its own state row, which is their sum."""

    facts = []
    for row, level, geography_id, value in (
        ("hi_01", "congressional_district", "5001700US1501", first),
        ("hi_02", "congressional_district", "5001700US1502", second),
        ("hi_total", "state", "0400000US15", first + second),
    ):
        fact = _soi_congressional_district_fact(
            measure_id,
            value,
            groupby_value_id=row,
            geography_level=level,
            geography_id=geography_id,
            dimensions=dimensions,
        )
        if source_column_id is not None:
            fact["layout"]["source_column_id"] = source_column_id
        facts.append(fact)
    return facts


def test_soi_congressional_district_targets_are_always_compiled() -> None:
    """Every compile carries the district rows that it can nest, with the
    materialization of their measure (microcosm#1760). Historic Table 2 gives
    none of these measures here, so the district file's own state row of each
    measure is its parent; it is the sum of its districts, so each district
    row keeps the file's value. The filer count (individuals on returns)
    nests like every other measure: it has no register of its own since
    7 December 2026. The premium tax credit, which the pinned feed reads from
    A85530 (additional Medicare tax), never compiles at any level
    (source-column exclusion)."""

    measures = (
        "return_count",
        "adjusted_gross_income",
        "taxable_interest_amount",
        "qualified_business_income_deduction_amount",
        "qualified_business_income_deduction_returns",
        "interest_paid_deduction_returns",
        "charitable_returns",
        "eitc_three_or_more_children_amount",
        "tax_filer_individual_count",
    )
    facts = [
        *packaged_reference_facts(),
        *_hawaii_district_file_rows("return_count", 100_000, 215_360),
        *_hawaii_district_file_rows("tax_filer_individual_count", 597_980, 702_020),
        *_hawaii_district_file_rows(
            "adjusted_gross_income", 10_000_000_000, 12_915_824_000
        ),
        *_hawaii_district_file_rows("taxable_interest_amount", 135_822_000, 64_178_000),
        *_hawaii_district_file_rows(
            "premium_tax_credit_amount",
            90_000_000,
            90_000_000,
            source_column_id="A85530",
        ),
        *_hawaii_district_file_rows(
            "qualified_business_income_deduction_amount",
            2_000_000_000,
            1_000_000_000,
        ),
        *_hawaii_district_file_rows(
            "qualified_business_income_deduction_returns", 12_345, 7_655
        ),
        # The pinned feed reads it from N19300 (line 8a mortgage interest, a
        # component of the line 10 deduction), which is not excluded.
        *_hawaii_district_file_rows(
            "interest_paid_deduction_returns",
            23_456,
            16_544,
            source_column_id="N19300",
        ),
        *_hawaii_district_file_rows("charitable_returns", 34_567, 15_433),
        *_hawaii_district_file_rows(
            "eitc_three_or_more_children_amount",
            45_678_901,
            4_321_099,
            dimensions={"eitc_child_count": "3plus"},
        ),
    ]

    registry = compile_us_fiscal_target_registry(
        facts,
        congressional_district_vintage_crosswalk=_HI_CROSSWALK,
        allow_unaged_dollar_targets=True,
    )

    assert not [
        spec.name
        for spec in registry.specs
        if spec.metadata.get("source_measure_id") == "premium_tax_credit_amount"
        and ".congressional_district_2022." in spec.metadata["ledger_source_record_id"]
    ]
    by_name = {spec.name: spec for spec in registry.specs}
    cd_specs = [
        spec
        for spec in registry.specs
        if spec.metadata.get("ledger_geography_level") == "congressional_district"
    ]
    assert collections.Counter(
        spec.metadata["source_measure_id"] for spec in cd_specs
    ) == dict.fromkeys(measures, 2)
    for spec in cd_specs:
        parent = by_name[spec.metadata["cross_grain_parent"]]
        assert parent.metadata["ledger_geography_level"] == "state"
        assert (
            parent.metadata["source_measure_id"] == spec.metadata["source_measure_id"]
        )
        assert ".hi_total." in parent.metadata["ledger_source_record_id"]
        assert float(spec.metadata["cross_grain_factor"]) == pytest.approx(1.0)
    by_measure = {
        spec.metadata["source_measure_id"]: spec
        for spec in cd_specs
        if spec.metadata.get("congressional_district_geoid") == "1501"
    }
    returns = by_measure["return_count"]
    assert returns.metadata["measure_mode"] == "indicator_sum"
    assert returns.metadata["source_variable"] == "count"
    assert returns.metadata["state_fips"] == "15"
    assert returns.metadata["congressional_district_geoid"] == "1501"
    assert returns.metadata["ledger_geography_id"] == "5001900US1501"
    assert returns.value == pytest.approx(100_000, rel=1e-12)

    agi = by_measure["adjusted_gross_income"]
    assert agi.metadata["measure_mode"] == "sum"
    assert agi.metadata["base_variable"] == "adjusted_gross_income"
    assert agi.value == pytest.approx(10_000_000_000, rel=1e-12)

    taxable_interest = by_measure["taxable_interest_amount"]
    assert taxable_interest.metadata["measure_mode"] == "sum"
    assert taxable_interest.metadata["source_variable"] == "taxable_interest_income"
    assert taxable_interest.metadata["base_variable"] == "taxable_interest_income"
    assert taxable_interest.value == pytest.approx(135_822_000, rel=1e-12)

    qbi = by_measure["qualified_business_income_deduction_amount"]
    assert qbi.metadata["measure_mode"] == "sum"
    assert qbi.metadata["source_variable"] == "qualified_business_income_deduction"
    assert qbi.metadata["base_variable"] == "qualified_business_income_deduction"
    assert qbi.value == pytest.approx(2_000_000_000, rel=1e-12)

    interest_returns = by_measure["interest_paid_deduction_returns"]
    assert interest_returns.metadata["measure_mode"] == "indicator_sum"
    assert interest_returns.metadata["base_variable"] == "interest_deduction"
    assert interest_returns.metadata["itemized_only"] == "true"
    assert interest_returns.value == pytest.approx(23_456, rel=1e-12)

    qbi_returns = by_measure["qualified_business_income_deduction_returns"]
    assert qbi_returns.metadata["measure_mode"] == "indicator_sum"
    assert (
        qbi_returns.metadata["base_variable"] == "qualified_business_income_deduction"
    )
    assert qbi_returns.value == pytest.approx(12_345, rel=1e-12)

    charitable_returns = by_measure["charitable_returns"]
    assert charitable_returns.metadata["measure_mode"] == "indicator_sum"
    assert charitable_returns.metadata["base_variable"] == "charitable_deduction"
    assert charitable_returns.metadata["itemized_only"] == "true"
    assert charitable_returns.value == pytest.approx(34_567, rel=1e-12)

    eitc_three_plus = by_measure["eitc_three_or_more_children_amount"]
    assert eitc_three_plus.metadata["measure_mode"] == "sum"
    assert eitc_three_plus.metadata["base_variable"] == "eitc"
    assert eitc_three_plus.metadata["ledger_filter_eitc_child_count"] == "3plus"
    assert eitc_three_plus.value == pytest.approx(45_678_901, rel=1e-12)

    filers = by_measure["tax_filer_individual_count"]
    assert filers.metadata["measure_mode"] == "sum"
    assert filers.metadata["source_variable"] == "tax_filer_individual_count"
    assert filers.value == pytest.approx(597_980, rel=1e-12)


@pytest.mark.parametrize(
    ("state_rows", "factor", "parent"),
    [
        (("file",), 2.0, "file"),
        (("ht2",), 4.0, "ht2"),
        (("file", "ht2"), 4.0, "ht2"),
    ],
    ids=["district-file", "historic-table-2", "both"],
)
def test_soi_congressional_district_rows_take_their_state_rows_level(
    state_rows: tuple[str, ...], factor: float, parent: str
) -> None:
    """The district rows of a concept nest in its state row (microcosm#1760).

    The compile divides the state row among the district rows of the state
    by their shares, so each district row takes one factor and the block adds
    up to the state row. Historic Table 2 is the state row of each concept
    that it gives. The district file's own state row is the parent of a
    concept that Historic Table 2 lacks, and leaves beside a Historic Table 2
    row: one state concept has one vintage. The compile writes no
    ``hierarchy_*`` key (row 4 retired with the feed re-pin); the shared
    operator records its ``cross_grain_*`` keys.
    """

    districts = [
        _soi_congressional_district_fact(
            "adjusted_gross_income",
            30_000_000_000,
            groupby_value_id="hi_01",
            geography_id="5001700US1501",
        ),
        _soi_congressional_district_fact(
            "adjusted_gross_income",
            70_000_000_000,
            groupby_value_id="hi_02",
            geography_id="5001700US1502",
        ),
    ]
    state_row_facts = {
        "file": _soi_congressional_district_fact(
            "adjusted_gross_income",
            200_000_000_000,
            groupby_value_id="hi_total",
            geography_level="state",
            geography_id="0400000US15",
        ),
        # Of the district rows' period: a child holds a share of its parent's
        # period.
        "ht2": _soi_capital_gains_fact(
            2023,
            source_record_id=(
                "irs_soi.ty2023.historic_table_2.state_broad.hi.all."
                "adjusted_gross_income"
            ),
            measure_id="adjusted_gross_income",
            value=400_000_000_000,
            geography_level="state",
            geography_id="0400000US15",
            layout_record_set_id="irs_soi.ty2023.historic_table_2.state_broad.hi",
        ),
    }

    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            *districts,
            *(state_row_facts[name] for name in state_rows),
        ],
        congressional_district_vintage_crosswalk=_HI_CROSSWALK,
        allow_unaged_dollar_targets=True,
    )

    agi = [
        spec
        for spec in registry.specs
        if spec.metadata.get("source_measure_id") == "adjusted_gross_income"
        and spec.metadata.get("state_fips") == "15"
    ]
    state = [spec for spec in agi if spec.metadata["ledger_geography_level"] == "state"]
    assert [spec.metadata["ledger_source_record_id"] for spec in state] == [
        state_row_facts[parent]["lineage"]["source_record_id"]
    ]
    cd_specs = {
        spec.metadata["congressional_district_geoid"]: spec
        for spec in agi
        if spec.metadata["ledger_geography_level"] == "congressional_district"
    }
    assert set(cd_specs) == {"1501", "1502"}
    for geoid, before in (("1501", 30_000_000_000), ("1502", 70_000_000_000)):
        spec = cd_specs[geoid]
        assert spec.value == pytest.approx(before * factor, rel=1e-12)
        assert float(spec.metadata["cross_grain_value_before"]) == before
        assert spec.metadata["cross_grain_parent"] == state[0].name
        assert not [key for key in spec.metadata if key.startswith("hierarchy_")]
    payload = json.loads(
        files("microcosm.build.us")
        .joinpath("fiscal_target_references.json")
        .read_text()
    )
    assert payload["target_profile"]["hierarchy_reconciliations"] == []


def test_acs_congressional_district_age_targets_are_always_compiled() -> None:
    facts = [
        *packaged_reference_facts(),
        _census_acs_population_age_fact(
            source_record_id=(
                "census_acs.acs1_2024.s0101.national_age.age_0_to_4.population"
            ),
            value=3_000_000,
        ),
        _census_acs_population_age_fact(
            source_record_id=(
                "census_acs.acs1_2024.s0101.state_age.01.age_0_to_4.population"
            ),
            value=240_000,
            geography_level="state",
            geography_id="0400000US01",
            layout_record_set_id="census_acs.acs1_2024.s0101.state_age.01",
        ),
        _census_acs_congressional_district_age_fact(),
    ]

    registry = compile_us_fiscal_target_registry(
        facts,
        allow_unaged_dollar_targets=True,
    )

    source_ids = {spec.metadata["ledger_source_record_id"] for spec in registry.specs}
    cd_specs = [
        spec
        for spec in registry.specs
        if spec.metadata.get("ledger_geography_level") == "congressional_district"
    ]
    assert not any("s0101.national_age" in source_id for source_id in source_ids)
    assert not any("s0101.state_age" in source_id for source_id in source_ids)
    assert not any(
        "s0101.national_age" in spec.metadata["ledger_source_record_id"]
        or "s0101.state_age" in spec.metadata["ledger_source_record_id"]
        for spec in registry.specs
    )
    assert len(cd_specs) == 1
    target = cd_specs[0]
    assert target.family == "census_population"
    assert target.metadata["materializer"] == "population_age"
    assert target.metadata["measure_mode"] == "indicator_sum"
    assert target.metadata["geography_scope"] == "congressional_district"
    assert target.metadata["state_fips"] == "01"
    assert target.metadata["congressional_district_geoid"] == "0101"
    assert target.metadata["ledger_geography_id"] == "5001900US0101"
    assert target.metadata["age_lower_bound"] == "0"
    assert target.metadata["age_upper_bound"] == "5"
    assert target.value == 42_000


def test_zero_support_ledger_facts_are_reviewed_exclusions() -> None:
    assert len(US_FISCAL_TARGET_SUPPORT_EXCLUSIONS) == 48
    assert all(
        source_record_id.startswith(("census_stc.", "hhs_acf_tanf.", "irs_soi."))
        for source_record_id in US_FISCAL_TARGET_SUPPORT_EXCLUSIONS
    )
    assert all(US_FISCAL_TARGET_SUPPORT_EXCLUSIONS.values())


def test_other_income_rows_are_reviewed_concept_exclusions() -> None:
    """E01200 — the field mapped to miscellaneous_income — is Form 4797 /
    Form 1040 line-14 business-property net gain/loss, not SOI Table 1.4's
    line-21 'other income' concept (microcosm#393 final determination), so
    all four other-income rows compare incompatible concepts regardless of
    sign and regardless of tax year. They must be registry-excluded at every
    vintage AND absent from a compiled registry, with a sibling Table 1.4 row
    surviving as the control. The pinned feed carries ty2020-ty2023 cells,
    and a ty2023-only exclusion let latest-vintage selection calibrate ty2022
    in its place (microcosm#956)."""
    row_keys = [
        f"irs_soi.ty2023.table_1_4.all.{measure}"
        for measure in _OTHER_INCOME_TABLE_1_4_MEASURES
    ]
    for key in row_keys:
        assert key in US_FISCAL_TARGET_SUPPORT_EXCLUSIONS
        assert "4797" in US_FISCAL_TARGET_SUPPORT_EXCLUSIONS[key]
    assert set(row_keys) <= US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS

    control_source_record_id = "irs_soi.ty2023.table_1_4.all.taxable_interest_amount"
    facts = [
        *packaged_reference_facts(),
        _soi_taxable_interest_fact(
            2023,
            source_record_id=control_source_record_id,
            value=240_000_000_000,
            layout_record_set_id="irs_soi.ty2023.table_1_4",
        ),
        *_other_income_table_1_4_facts((2020, 2021, 2022, 2023)),
    ]
    registry = compile_us_fiscal_target_registry(
        facts, allow_unaged_dollar_targets=True
    )
    by_source_record_id = {
        spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs
    }
    assert not [
        source_record_id
        for source_record_id in by_source_record_id
        if ".table_1_4.all.other_income_" in source_record_id
    ]
    assert control_source_record_id in by_source_record_id


def test_other_income_older_vintages_are_live_rows_the_scope_must_drop(
    monkeypatch,
) -> None:
    """The ty2020-ty2022 facts above are not inert: without the all-vintage
    scope the ty2023 keys still drop only their own vintage, latest-vintage
    selection hands every key to ty2022, and the compile refuses that
    fallback by name. With the exclusions lifted too, all four ty2023 rows
    compile, so the fact shape binds."""
    facts = [
        *packaged_reference_facts(),
        *_other_income_table_1_4_facts((2020, 2021, 2022, 2023)),
    ]
    monkeypatch.setattr(
        fiscal_targets, "US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS", frozenset()
    )
    with pytest.raises(ValueError, match="bypassed by another source vintage") as error:
        compile_us_fiscal_target_registry(facts, allow_unaged_dollar_targets=True)
    for measure in _OTHER_INCOME_TABLE_1_4_MEASURES:
        assert (
            f"irs_soi.ty2022.table_1_4.all.{measure} would calibrate in place of "
            f"excluded irs_soi.ty2023.table_1_4.all.{measure}"
        ) in str(error.value)

    for measure in _OTHER_INCOME_TABLE_1_4_MEASURES:
        monkeypatch.delitem(
            US_FISCAL_TARGET_SUPPORT_EXCLUSIONS,
            f"irs_soi.ty2023.table_1_4.all.{measure}",
        )
    registry = compile_us_fiscal_target_registry(
        facts, allow_unaged_dollar_targets=True
    )
    compiled = {spec.metadata["ledger_source_record_id"] for spec in registry.specs}
    assert {
        f"irs_soi.ty2023.table_1_4.all.{measure}"
        for measure in _OTHER_INCOME_TABLE_1_4_MEASURES
    } <= compiled


@pytest.mark.parametrize(
    ("excluded_year", "other_year"),
    [(2023, 2022), (2022, 2023)],
    ids=["older-vintage-fallback", "newer-vintage"],
)
def test_exclusion_vintage_bypass_fails_closed_naming_the_id(
    monkeypatch, excluded_year, other_year
) -> None:
    """A reviewed exclusion keyed to one vintage must not quietly hand its
    target to another vintage of the same cell. The compile, and the receipt
    that replays it, refuse the selected fact by name; without the other
    vintage the exclusion holds and nothing raises."""
    excluded = f"irs_soi.ty{excluded_year}.table_1_4.all.taxable_interest_amount"
    other = f"irs_soi.ty{other_year}.table_1_4.all.taxable_interest_amount"
    monkeypatch.setitem(
        US_FISCAL_TARGET_SUPPORT_EXCLUSIONS, excluded, "test: synthetic exclusion"
    )

    def fact(tax_year: int, source_record_id: str) -> dict[str, object]:
        return _soi_taxable_interest_fact(
            tax_year,
            source_record_id=source_record_id,
            value=240_000_000_000,
            layout_record_set_id=f"irs_soi.ty{tax_year}.table_1_4",
        )

    facts = [
        *packaged_reference_facts(),
        fact(excluded_year, excluded),
        fact(other_year, other),
    ]
    message = f"{other} would calibrate in place of excluded {excluded}"
    with pytest.raises(ValueError, match=re.escape(message)):
        compile_us_fiscal_target_registry(facts, allow_unaged_dollar_targets=True)
    with pytest.raises(ValueError, match=re.escape(message)):
        us_fiscal_target_exclusion_receipt(facts)

    registry = compile_us_fiscal_target_registry(
        facts[:-1], allow_unaged_dollar_targets=True
    )
    compiled = {spec.metadata["ledger_source_record_id"] for spec in registry.specs}
    assert excluded not in compiled


def test_tips_return_count_is_excluded_at_every_vintage() -> None:
    """Decision d179: the #451 W-2 Box 7 return-count exclusion holds at every
    vintage. The ty2020 fact carries the same 6,038,613 returns as the
    excluded ty2023 row and used to calibrate in its place as a reviewed
    bypass. Now no vintage compiles, the receipt lists each one under the
    all-vintage rule, nothing is allowed through, and a sibling Table 1.4 row
    still compiles as the control."""
    tips_ids = [_W2_TIPS_RETURN_COUNT.format(year=year) for year in (2020, 2023, 2024)]
    control = "irs_soi.ty2023.table_1_4.all.taxable_interest_amount"
    facts = [
        *packaged_reference_facts(),
        *(_w2_tips_return_count_fact(year) for year in (2020, 2023, 2024)),
        _soi_taxable_interest_fact(
            2023,
            source_record_id=control,
            value=240_000_000_000,
            layout_record_set_id="irs_soi.ty2023.table_1_4",
        ),
    ]

    registry = compile_us_fiscal_target_registry(
        facts, allow_unaged_dollar_targets=True
    )
    compiled = {spec.metadata["ledger_source_record_id"] for spec in registry.specs}
    assert not compiled & set(tips_ids)
    assert control in compiled

    rules = us_fiscal_target_exclusion_receipt(facts)["rules"]
    assert rules["all_vintage_reviewed_exclusion"]["source_record_ids"] == sorted(
        tips_ids
    )
    assert rules["reviewed_exclusion"]["source_record_ids"] == []
    assert rules["allowlisted_vintage_bypass"] == {
        "action": "allowed",
        "scope": "selected at target_period in place of an excluded vintage",
        "bypasses": [],
        "source_record_ids": [],
    }


def test_reviewed_vintage_bypass_compiles_and_is_receipted(monkeypatch) -> None:
    """The bypass register is empty since d179, but the mechanism stays: a
    reviewed bypass calibrates in place of the vintage it falls back past,
    and the receipt discloses it with that exclusion and its reason."""
    excluded = "irs_soi.ty2023.table_1_4.all.taxable_interest_amount"
    bypass = "irs_soi.ty2020.table_1_4.all.taxable_interest_amount"
    monkeypatch.setitem(
        US_FISCAL_TARGET_SUPPORT_EXCLUSIONS, excluded, "test: synthetic exclusion"
    )
    monkeypatch.setitem(
        US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES, bypass, "test: reviewed bypass"
    )
    facts = [
        *packaged_reference_facts(),
        *(
            _soi_taxable_interest_fact(
                tax_year,
                source_record_id=source_record_id,
                value=240_000_000_000,
                layout_record_set_id=f"irs_soi.ty{tax_year}.table_1_4",
            )
            for tax_year, source_record_id in ((2023, excluded), (2020, bypass))
        ),
    ]

    registry = compile_us_fiscal_target_registry(
        facts, allow_unaged_dollar_targets=True
    )
    compiled = {spec.metadata["ledger_source_record_id"] for spec in registry.specs}
    assert bypass in compiled
    assert excluded not in compiled

    rules = us_fiscal_target_exclusion_receipt(facts)["rules"]
    assert rules["allowlisted_vintage_bypass"]["source_record_ids"] == [bypass]
    assert rules["allowlisted_vintage_bypass"]["bypasses"] == [
        {
            "source_record_id": bypass,
            "bypassed_exclusions": [excluded],
            "reason": "test: reviewed bypass",
        }
    ]
    assert rules["reviewed_exclusion"]["source_record_ids"] == [excluded]


def test_all_vintage_scope_is_vintage_invariant_and_cell_exact() -> None:
    """Invariant (decision d179): an all-vintage entry drops its cell at every
    tax-year token, and a sibling cell of the same record set only when that
    sibling is itself an entry. Checked over generated vintages (ty/cy/fy
    prefixes and bare years) and sibling measures. Hypothesis is a workspace
    dependency; the wheels job installs no test extras, so it skips there."""
    pytest.importorskip("hypothesis")
    from hypothesis import given, settings
    from hypothesis import strategies as st

    entries = sorted(US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS)
    assert all(entry.split(".")[1] == "ty2023" for entry in entries)

    def at_vintage(entry: str, token: str) -> str:
        source, _, rest = entry.split(".", 2)
        return f"{source}.{token}.{rest}"

    @settings(max_examples=300, deadline=None)
    @given(
        entry=st.sampled_from(entries),
        token=st.builds(
            lambda prefix, year: f"{prefix}{year}",
            st.sampled_from(["ty", "cy", "fy", ""]),
            st.integers(1990, 2099),
        ),
        measure=st.sampled_from(
            [
                "amount",
                "taxpayer_count",
                "return_count",
                "taxable_interest_amount",
                "other_income_net_loss_amount",
            ]
        ),
    )
    def check(entry: str, token: str, measure: str) -> None:
        assert fiscal_targets._is_all_vintage_support_exclusion(
            at_vintage(entry, token)
        )
        sibling = at_vintage(entry, token).rsplit(".", 1)[0] + "." + measure
        entries_at_vintage = {at_vintage(other, token) for other in entries}
        assert fiscal_targets._is_all_vintage_support_exclusion(sibling) == (
            sibling in entries_at_vintage
        )

    check()


def test_exclusion_vintage_scope_registers_are_consistent() -> None:
    """Each all-vintage entry is a register key, and each bypass is another
    vintage of exactly one register key that is not all-vintage scoped (else
    it could never be selected) and says why it may calibrate."""
    period_free = fiscal_targets._period_free_source_record_id
    assert US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS <= set(
        US_FISCAL_TARGET_SUPPORT_EXCLUSIONS
    )
    assert US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS == {
        *(
            f"irs_soi.ty2023.table_1_4.all.{measure}"
            for measure in _OTHER_INCOME_TABLE_1_4_MEASURES
        ),
        _W2_TIPS_RETURN_COUNT.format(year=2023),
    }
    assert US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES == {}
    for source_record_id, reason in US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES.items():
        assert reason
        assert source_record_id not in US_FISCAL_TARGET_SUPPORT_EXCLUSIONS
        matches = [
            key
            for key in US_FISCAL_TARGET_SUPPORT_EXCLUSIONS
            if period_free(key) == period_free(source_record_id)
        ]
        assert len(matches) == 1, (source_record_id, matches)
        assert matches[0] not in US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS
    assert period_free(
        "cms_medicaid.month2024_12.state_enrollment.ca.total_chip_enrollment"
    ) == ("cms_medicaid.state_enrollment.ca.total_chip_enrollment")


def test_exclusion_receipt_lists_the_ids_each_rule_acts_on(monkeypatch) -> None:
    """One synthetic feed exercises all five rules. The M-CHIP and all-vintage
    rules list every vintage the feed carries (both CMS months even though a
    2024 build selects only 2024-12), exact-key hits land under
    reviewed_exclusion, the source-column rule lists the facts read from a
    listed column and not the one read from the right column, and the
    allowlisted bypass is the fact selection activates. The receipt is plain
    JSON."""
    synthetic, expected = _exclusion_rule_synthetic_feed(monkeypatch)
    _separate_corrected_columns(synthetic)
    facts = [*packaged_reference_facts(), *synthetic]

    receipt = us_fiscal_target_exclusion_receipt(facts, target_period=2024)

    assert json.loads(json.dumps(receipt, allow_nan=False)) == receipt
    assert receipt["target_period"] == "2024"
    rules = receipt["rules"]
    assert {name: rule["action"] for name, rule in rules.items()} == {
        "reviewed_exclusion": "dropped",
        "all_vintage_reviewed_exclusion": "dropped",
        "source_column_concept_exclusion": "dropped",
        "deferred_district_measure": "dropped",
        "partial_year_record_set": "dropped",
        "m_chip_state_chip_enrollment": "dropped",
        "allowlisted_vintage_bypass": "allowed",
    }
    assert rules["deferred_district_measure"]["entries"] == dict(
        sorted(fiscal_targets.US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES.items())
    )
    for name, ids in expected.items():
        assert rules[name]["source_record_ids"] == ids, name
    assert rules["all_vintage_reviewed_exclusion"]["entries"] == sorted(
        US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS
    )
    assert rules["m_chip_state_chip_enrollment"]["state_fips"] == sorted(
        _M_CHIP_STATE_FIPS
    )
    assert [
        (entry["measure_id"], entry["source_column_id"])
        for entry in rules["source_column_concept_exclusion"]["entries"]
    ] == sorted(US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS)


def test_source_column_exclusion_drops_only_the_mislabeled_column(
    no_deferred_district_measures,
) -> None:
    """A congressional-district fact labelled limited_state_local_taxes but read
    from N18425/A18425 (state and local income taxes, Schedule A line 5a), or
    labelled premium_tax_credit but read from N85530 (additional Medicare
    tax), never compiles, at any geography; the same measures read from
    A18460 and N85770, the columns a corrected package would read, compile
    (microcosm#1038)."""
    mislabeled = [
        _cd_column_fact("limited_state_local_taxes_returns", "N18425"),
        _cd_column_fact("limited_state_local_taxes_amount", "A18425"),
        _cd_column_fact(
            "limited_state_local_taxes_returns",
            "N18425",
            groupby_value_id="hi_total",
            geography_level="state",
            geography_id="0400000US15",
        ),
    ]
    corrected = _cd_column_fact(
        "limited_state_local_taxes_amount",
        "A18460",
        groupby_value_id="hi_total",
        geography_level="state",
        geography_id="0400000US15",
    )
    medicare = _cd_column_fact("premium_tax_credit_returns", "N85530")
    ptc = _cd_column_fact(
        "premium_tax_credit_returns",
        "N85770",
        groupby_value_id="hi_total",
        geography_level="state",
        geography_id="0400000US15",
    )
    # The amount twin too: the removed record-set check dropped every
    # district PTC amount; the register keeps A85770, the premium tax credit.
    ptc_amount = _cd_column_fact(
        "premium_tax_credit_amount",
        "A85770",
        groupby_value_id="hi_total",
        geography_level="state",
        geography_id="0400000US15",
    )
    mislabeled = [*mislabeled, medicare]
    _separate_corrected_columns([corrected, ptc, ptc_amount])
    facts = [*packaged_reference_facts(), *mislabeled, corrected, ptc, ptc_amount]

    registry = compile_us_fiscal_target_registry(
        facts, allow_unaged_dollar_targets=True
    )

    compiled = {spec.metadata["ledger_source_record_id"] for spec in registry.specs}
    assert not compiled & {fact["lineage"]["source_record_id"] for fact in mislabeled}
    assert corrected["lineage"]["source_record_id"] in compiled
    assert ptc["lineage"]["source_record_id"] in compiled
    assert ptc_amount["lineage"]["source_record_id"] in compiled
    rule = us_fiscal_target_exclusion_receipt(facts)["rules"][
        "source_column_concept_exclusion"
    ]
    assert rule["source_record_ids"] == sorted(
        fact["lineage"]["source_record_id"] for fact in mislabeled
    )


def test_source_column_exclusions_name_the_columns_their_guides_define() -> None:
    """Each entry's reason names its own column and what its measure id means,
    as 22incddocguide.docx defines them: N18425/A18425 (state and local income
    taxes, Schedule A line 5a) stand in for the limited deduction N18460/A18460
    (line 5e) and N85530/A85530 (additional Medicare tax) for the premium tax
    credit N85770/A85770."""
    right_columns = {
        ("limited_state_local_taxes_returns", "N18425"): "N18460",
        ("limited_state_local_taxes_amount", "A18425"): "A18460",
        ("premium_tax_credit_returns", "N85530"): "N85770",
        ("premium_tax_credit_amount", "A85530"): "A85770",
    }
    assert set(US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS) == set(right_columns)
    for key, reason in US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS.items():
        measure_id, column = key
        assert column in reason
        # Counts read N columns and amounts read A columns.
        assert column[0] == ("N" if measure_id.endswith("_returns") else "A")
        assert right_columns[key] in reason
        assert right_columns[key][0] == column[0]


def test_source_column_exclusion_refuses_a_district_fact_without_a_column() -> None:
    """A congressional-district fact of a listed measure that names no IRS
    column refuses the compile and the receipt, because the register could not
    tell a mislabeled column from a corrected one. A Historic Table 2 fact of
    the same measure without a column (the US package publishes none) still
    compiles."""
    unnamed = _soi_congressional_district_fact(
        "limited_state_local_taxes_amount",
        250_000_000.0,
        groupby_value_id="hi_total",
        geography_level="state",
        geography_id="0400000US15",
    )
    ht2 = _soi_capital_gains_fact(
        2022,
        source_record_id=(
            "irs_soi.ty2022.historic_table_2.us.all.limited_state_local_taxes_amount"
        ),
        measure_id="limited_state_local_taxes_amount",
        value=122_000_000_000.0,
    )
    reference = packaged_reference_facts()

    for facts in ([*reference, unnamed], [*reference, ht2, unnamed]):
        with pytest.raises(fiscal_targets.MissingSoiSourceColumnError):
            compile_us_fiscal_target_registry(facts, allow_unaged_dollar_targets=True)
        with pytest.raises(fiscal_targets.MissingSoiSourceColumnError):
            us_fiscal_target_exclusion_receipt(facts)
    registry = compile_us_fiscal_target_registry(
        [*reference, ht2], allow_unaged_dollar_targets=True
    )
    assert ht2["lineage"]["source_record_id"] in {
        spec.metadata["ledger_source_record_id"] for spec in registry.specs
    }


#: Two Hawaii source districts merged into one current district, so the
#: crosswalk sums them under one contributor's layout.
_HI_MERGE_CROSSWALK = [
    {
        "source_geography_id": "5001700US1501",
        "target_geography_id": "5001900US1501",
        "weight": 1.0,
    },
    {
        "source_geography_id": "5001700US1502",
        "target_geography_id": "5001900US1501",
        "weight": 1.0,
    },
]


def _hi_salt_district_fact(number: int, column: str | None, value: float):
    if column is None:
        return _soi_congressional_district_fact(
            "limited_state_local_taxes_amount",
            value,
            groupby_value_id=f"hi_0{number}",
            geography_id=f"5001700US150{number}",
        )
    return _cd_column_fact(
        "limited_state_local_taxes_amount",
        column,
        value=value,
        groupby_value_id=f"hi_0{number}",
        geography_level="congressional_district",
        geography_id=f"5001700US150{number}",
    )


@pytest.mark.parametrize(
    "columns",
    [("A18460", "A18425"), ("A18425", "A18460")],
    ids=["kept-first", "excluded-first"],
)
def test_source_column_exclusion_runs_before_the_crosswalk_merges(
    columns, no_deferred_district_measures
) -> None:
    """The crosswalk sums source districts into one current district under one
    contributor's layout, so the column check runs on each source fact first.
    A mixed record set cannot supply a complete sum in either order."""
    facts = [
        _hi_salt_district_fact(number, column, value)
        for number, column, value in zip((1, 2), columns, (100.0, 200.0), strict=True)
    ]
    state_row = _cd_column_fact(
        "limited_state_local_taxes_amount",
        "A18460",
        value=300.0,
        groupby_value_id="hi_total",
        geography_level="state",
        geography_id="0400000US15",
    )
    feed = [*packaged_reference_facts(), *facts, state_row]

    for run in (compile_us_fiscal_target_registry, us_fiscal_target_exclusion_receipt):
        options = (
            {"allow_unaged_dollar_targets": True}
            if run is compile_us_fiscal_target_registry
            else {}
        )
        with pytest.raises(ValueError) as error:
            run(
                feed,
                congressional_district_vintage_crosswalk=_HI_MERGE_CROSSWALK,
                **options,
            )
        for token in (facts[0]["layout"]["record_set_id"], *columns):
            assert token in str(error.value)


@pytest.mark.parametrize(
    "columns",
    [("A18460", None), (None, "A18460"), ("A18425", None), (None, "A18425")],
)
def test_missing_column_refuses_before_the_crosswalk_merges(columns) -> None:
    """A district fact of a listed measure with no column refuses in any merge
    order: the crosswalk cannot hide it behind a contributor that has one, nor
    behind an excluded one (#1224 review)."""
    feed = [
        *packaged_reference_facts(),
        *(
            _hi_salt_district_fact(number, column, 100.0)
            for number, column in zip((1, 2), columns, strict=True)
        ),
    ]

    with pytest.raises(fiscal_targets.MissingSoiSourceColumnError):
        compile_us_fiscal_target_registry(
            feed,
            congressional_district_vintage_crosswalk=_HI_MERGE_CROSSWALK,
            allow_unaged_dollar_targets=True,
        )
    with pytest.raises(fiscal_targets.MissingSoiSourceColumnError):
        us_fiscal_target_exclusion_receipt(
            feed, congressional_district_vintage_crosswalk=_HI_MERGE_CROSSWALK
        )


def test_exclusion_receipt_is_complete_for_any_subfeed(monkeypatch) -> None:
    """Invariant (receipt completeness): each rule lists exactly the facts it
    drops or allows. For any subset of the five-rule synthetic feed, each rule
    lists exactly the full feed's ids for that rule that the subset carries.
    Hypothesis is a workspace dependency; the wheels job installs no test
    extras, so it skips there."""
    pytest.importorskip("hypothesis")
    from hypothesis import given, settings
    from hypothesis import strategies as st

    synthetic, expected = _exclusion_rule_synthetic_feed(monkeypatch)
    _separate_corrected_columns(synthetic)
    ids = [fiscal_targets._source_record_id(fact) for fact in synthetic]
    reference = packaged_reference_facts()

    @settings(max_examples=20, deadline=None)
    @given(
        mask=st.lists(st.booleans(), min_size=len(synthetic), max_size=len(synthetic))
    )
    def check(mask: list[bool]) -> None:
        kept = [fact for fact, keep in zip(synthetic, mask, strict=True) if keep]
        kept_ids = {i for i, keep in zip(ids, mask, strict=True) if keep}
        rules = us_fiscal_target_exclusion_receipt(
            [*reference, *kept], target_period=2024
        )["rules"]
        for name, full in expected.items():
            assert rules[name]["source_record_ids"] == sorted(set(full) & kept_ids)

    check()


def test_exclusion_vintage_scope_fails_closed_for_any_vintage_pair(
    monkeypatch,
) -> None:
    """Invariant (no silent fallback): when one vintage of a cell is an
    exact-vintage exclusion and another vintage is present, the compile and
    the receipt refuse the other vintage by name unless it is a reviewed
    bypass, which then calibrates in the excluded row's place. Checked over
    generated vintage pairs, older and newer, up to the 2024 build period.
    Hypothesis is a workspace dependency; the wheels job installs no test
    extras, so it skips there."""
    pytest.importorskip("hypothesis")
    from hypothesis import given, settings
    from hypothesis import strategies as st

    reference = packaged_reference_facts()

    def fact(tax_year: int, source_record_id: str) -> dict[str, object]:
        return _soi_taxable_interest_fact(
            tax_year,
            source_record_id=source_record_id,
            value=240_000_000_000,
            layout_record_set_id=f"irs_soi.ty{tax_year}.table_1_4",
        )

    @settings(max_examples=25, deadline=None)
    @given(
        years=st.lists(st.integers(2015, 2024), min_size=2, max_size=2, unique=True),
        reviewed=st.booleans(),
    )
    def check(years: list[int], reviewed: bool) -> None:
        excluded_year, other_year = years
        excluded = f"irs_soi.ty{excluded_year}.table_1_4.all.taxable_interest_amount"
        other = f"irs_soi.ty{other_year}.table_1_4.all.taxable_interest_amount"
        facts = [*reference, fact(excluded_year, excluded), fact(other_year, other)]
        with monkeypatch.context() as patch:
            patch.setitem(US_FISCAL_TARGET_SUPPORT_EXCLUSIONS, excluded, "test")
            if reviewed:
                patch.setitem(
                    US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES, other, "test"
                )
                registry = compile_us_fiscal_target_registry(
                    facts, allow_unaged_dollar_targets=True
                )
                compiled = {
                    spec.metadata["ledger_source_record_id"] for spec in registry.specs
                }
                assert other in compiled
                assert excluded not in compiled
                rules = us_fiscal_target_exclusion_receipt(facts)["rules"]
                assert rules["allowlisted_vintage_bypass"]["source_record_ids"] == [
                    other
                ]
            else:
                message = f"{other} would calibrate in place of excluded {excluded}"
                with pytest.raises(ValueError, match=re.escape(message)):
                    compile_us_fiscal_target_registry(
                        facts, allow_unaged_dollar_targets=True
                    )
                with pytest.raises(ValueError, match=re.escape(message)):
                    us_fiscal_target_exclusion_receipt(facts)

    check()


def test_pinned_feed_exclusion_receipt(pinned_feed_national_state_surface) -> None:
    """On the pinned feed the receipt names the 42 M-CHIP CHIP ids (21 states
    x 2 CMS months), the 16 other-income ids (ty2020-ty2023) and the ty2020
    tips return count, and allows no vintage bypass (decision d179).

    Since the re-pin to Chronicle 13294b93 (microcosm#1760): the feed holds no
    ty2023 copy of the tips table; the district file reads the right IRS
    columns for SALT and the premium tax credit, so the source-column guard
    drops no fact (microcosm#1038); and each deferred district measure drops
    436 translated district facts. Since microcosm#1731 four measures are
    deferred (the premium tax credit and the mortgage interest paid, amounts
    and returns), 1,744 facts; the fourteen of the re-pin dropped 6,104."""
    _, _, receipt = pinned_feed_national_state_surface
    rules = receipt["rules"]
    m_chip_ids = rules["m_chip_state_chip_enrollment"]["source_record_ids"]
    assert len(m_chip_ids) == 42
    assert {
        (source_record_id.split(".")[1], source_record_id.split(".")[3])
        for source_record_id in m_chip_ids
    } == {
        (month, US_STATE_FIPS_TO_POSTAL[state_fips].lower())
        for month in ("month2024_12", "month2025_12")
        for state_fips in _M_CHIP_STATE_FIPS
    }
    assert rules["all_vintage_reviewed_exclusion"]["source_record_ids"] == sorted(
        [
            *(
                f"irs_soi.ty{tax_year}.table_1_4.all.{measure}"
                for tax_year in (2020, 2021, 2022, 2023)
                for measure in _OTHER_INCOME_TABLE_1_4_MEASURES
            ),
            _W2_TIPS_RETURN_COUNT.format(year=2020),
        ]
    )
    assert rules["allowlisted_vintage_bypass"]["source_record_ids"] == []
    assert rules["source_column_concept_exclusion"]["source_record_ids"] == []
    deferred = rules["deferred_district_measure"]["source_record_ids"]
    measures = fiscal_targets.US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES
    assert len(measures) == 4
    assert {
        measure: sum(
            f".{measure}." in source_record_id for source_record_id in deferred
        )
        for measure in measures
    } == dict.fromkeys(measures, 436)
    assert len(deferred) == 4 * 436


def test_pinned_feed_national_state_surface_restores_the_fences(
    pinned_feed_national_state_surface,
) -> None:
    """The release surface on the pinned feed: 31,748 compiled
    targets after Medicaid substitution (the full surface, at 4cc4cfb7a147),
    6,102 national_state targets at registry 4dfe25b1238a, 32 CHIP rows none
    of them for an M-CHIP state, no other-income row and no tips return count.
    Three changes took it from 33,250 compiled (full bf021cdc9749) and
    national_state c698e70d33ce, at the same national_state count:
    microcosm#1035 chooses the capital-gains control by concept and period,
    which returns the 51 Historic Table 2 state return counts to Table 1.4
    shares; microcosm#1038 drops the congressional-district capital-gains US
    rows and the congressional-district SALT and premium-tax-credit rows read
    from the wrong IRS column, all on the full surface, and names the
    denominator (soi_share_total_source_record_id) on the 102 Historic Table 2
    capital-gains rows of national_state; microcosm#1030 reads the restamped
    W-2 tips amount at TY2020. The district file no longer carries SALT or
    premium-tax-credit district rows, so the crosswalk no longer copies the
    36 Historic Table 2 rows of those measures to the nine at-large
    districts; they repeated their state rows. The hierarchy value ranks
    (each group-by value's row in its source table, which the version
    hashes) moved it from 3aa2a0830e7d; microcosm#1343 moved the
    version from 3fad14f85468 by re-pinning to a feed that gives three
    dimension values one label each (the version hashes hierarchy labels);
    microcosm#1227 moved it from e1f9906bf0e0 by doubling the eight Table
    2.5 EITC child total rows, whose uprating source sum had counted each
    split twice; microcosm#1206 moved it from f96be9f41781 by binding the
    Part B premium target to gross_medicare_part_b_premium_if_enrolled.
    None of the four changed the counts.
    The 408 state AGI-band rows of
    microcosm#940 (51 states x 4 bands x 2 measures) took it from 32,842 /
    5,694 at d315c75804ef on the c5e5bf8 feed; before microcosm#956 it was
    32,867 / 5,719 at d5f9d854fe11, and before decision d179 dropped the
    ty2020 tips return count it was 32,843 / 5,695 at 386fac439e77
    (docs/us-chronicle-feed-repin.md, docs/us-soi-capital-gains-concepts.md).

    The re-pin to Chronicle 13294b93 (microcosm#1760) took it to 28,116
    compiled targets (full b7c55cc9d809) and 6,316 national_state targets
    (bfd10d9474d8): the district file lost its own state and US rows, its
    newly read measures are deferred, the Historic Table 2 state package
    carries charitable contributions and the QBI deduction (+204 state rows,
    +2 US QBI rows), Table 1.4 gained eight partnership and S corporation rows,
    and the source revisions of chronicle#449 move values. The tips amount is
    the truthfully stamped ty2020 row.

    Decision 2 of microcosm#1760 took it to 28,101 compiled targets (full
    47d0fdda6c12) and 6,301 national_state targets (66fca9192006): fourteen
    Historic Table 2 US rows and the second copy of the US return count stop
    binding beside a newer Publication 1304 row (microcosm#1243), and the
    state rows of those quantities take the level of the newer row.

    A known gap then holds 102 rows out of national_state, 6,199 targets
    (2d99e5fddc8a): the Historic Table 2 state rows of the charitable
    deduction, which cannot be met together with the only national row of
    that quantity. The compiled registry keeps them.

    The shared rule of one target for each calibration cell (review of
    microcosm#1791) took it to 28,099 (full e630858e12b1) and 6,197
    (0bf9adfacd17): Table 1.2 gives the TY2023 national return count and
    adjusted gross income with the values of Table 1.1, so those two cells
    keep one target each.

    The re-pin to Chronicle e24e290e (microcosm#1760) took it to 28,095
    (full c5fab741c9b2) and 6,295 (c4f3666efca6): three Schedule A items are
    pairs of the national-to-state pass under Table 2.1, so the Historic Table
    2 US rows of SALT and real estate taxes stop binding (four rows), and the
    102 charitable state rows that a known gap held out bind again, at the
    national level.

    One call of the operator over the country, state and district rows
    (microcosm#1760) took it to 27,174 (full e7d30aa39523), with
    national_state unchanged: each district row nests in its state row after
    the state row took its national control, so the full surface binds no
    district row raw. 921 district rows leave: 441 in the eight states that
    are at-large on the source plan (nine seats for each of 49 measures),
    which copy their state rows; the 436 rows of the filer count, whose state
    and US rows the compile then dropped; and 44 rows of states whose factor
    is outside the bridge's band around the median.

    Keeping the filer count's Historic Table 2 state rows and its US row
    (ruled 7 December 2026) took it to 27,653 (full a2c0261bfc3a) and 6,347
    (90acdb8028d1): the 52 rows bind, and 427 district rows nest in the state
    rows (its nine at-large rows leave with the others').

    The move of the SOI state, US and district rows to tax year 2023
    (microcosm#1760) took it to 27,436 (full bdd8f541c79e) and 6,449
    (4c88dc9efc48). The TY2023 state AGI-band package splits the top band of
    taxable interest at $1 million (+204 state rows, -102). The TY2023
    district file is on the 118th Congress's plan and has no EITC amount
    (-427 district rows). Montana has two districts on that plan, so its rows
    nest, and only the seven seats of the seven at-large states leave (+2
    rows for each of the 49 measures). 34 district rows are outside the
    bridge's band, not 44 (+10).

    Folding rows 1 to 3 of microcosm#1760 into the one call kept 27,436
    targets (full 3597bda1b526) and 6,449 (a23a596c09e5): the capital-gains
    and taxable-interest rows are pairs of the national pass and the state
    AGI bands a partition of their state total, so the same targets bind,
    476 values move in the last bits (467 state rows and 9 US rows of
    Historic Table 2), and their metadata names the one call.

    The merge of microcosm#1905 took it to 27,385 (full cb3e4f39156e) and
    6,398 (05a49010dfa4): 53 CMS ACA rows come in (2 US, 51 state), and the 104 stale SOI premium
    tax credit rows that the newer CMS ACA rows replace go out (2 US, 102
    state).

    Fix 3 of microcosm#1760 took it to 27,349 (full b6966485f127) and 6,362
    (a8805987b7ec): the 34 filing-season rows count a part of a year and
    bind no target, and the 2 Historic Table 2 US rows of the earned income
    credit stop binding beside their Table 2.5 control.

    One national row for each column (fixes 1, 3 and 4 of microcosm#1760)
    took it to 27,340 (full 0556df040b7f) and 6,353 (13c14c2ccffd): the 7
    Table 4.3 rows of the returns excluding dependents, the US row of the
    credit for three or more children and the Table 2.1 itemized total stop
    binding, and no value moves.

    The re-pin to Chronicle 00151520 (microcosm#1760) kept 27,340 (full
    af4c8262dad1) and 6,353 (2d3b382a0cdd): the 7 Table 1.4 rows of
    chronicle#463 bind in place of the 2 Table 4.3 rows of taxable interest
    and 5 Historic Table 2 US rows (ordinary and qualified dividends, the
    returns with taxable income), and the state, band and district rows of
    the seven quantities take the level of their Table 1.4 rows.

    Ten district measures left the deferred register (microcosm#1731) and
    took it to 31,630 (full 4b31698a34db): the 4,290 district rows of wages,
    taxable income, the child tax credit, real estate taxes and limited state
    and local taxes (429 each) nest in their Historic Table 2 state rows.
    national_state binds no district row and keeps 6,353 (2d3b382a0cdd).

    The district feed (microcosm#1731) took it to 34,204 (full
    00b5b3e501cc): the 2,574 rows of the district file's AGI classes from
    $100,000 up (three classes in 429 districts, returns and AGI) nest in
    the state bands. national_state keeps 6,353 (2d3b382a0cdd).

    The returns with itemized deductions (microcosm#1731) took it to 34,685
    (full 9da04c4e9ef7) and 6,405 (a4f42948d4ad): the Table 2.1 row binds as
    the national control of the 51 Historic Table 2 state rows of column
    N04470, which take its level, and 429 district rows nest in them. The
    Historic Table 2 US row of the column binds nothing beside it.

    The merge of main with the SNAP households counted by average month
    (microcosm#1713) moved the versions and no count: the 52 SNAP household
    rows carry ``indicator_months``, so full is a22ca07e5e19 and
    national_state 499c0d22b30a.

    The FNS average monthly SNAP persons of microcosm#1850, merged in with
    microcosm#1994, took it to 34,737 (full ef276eab3bd5) and 6,457
    (62682ebfc88f): its 51 state rows and its US row bind, and the subset
    relation that ``us/cross_grain_declarations.json`` declares ties the
    state rows to the US row, as for the household rows.

    Measured again for the merge of main with microcosm#1228 (the signed
    net-income rows): the six measures bind their signed concepts on 312
    Historic Table 2 rows in both surfaces and 2,548 district rows in full.
    The counts hold: 34,737 (full 36bc9233a7d7) and 6,457 (national_state
    3e4b17120342).

    Measured again for the merge of main with microcosm#2121 (microcosm#1539):
    the A06500 and N06500 rows bind Form 1040 line 22 as
    ``income_tax_after_nonrefundable_credits`` in place of ``income_tax``,
    which changes their metadata and hierarchy. Every value holds, as do the
    counts of 34,737 (full 9e4ba7540017) and 6,457 (national_state
    76f12da6ac4f).

    Measured again for microcosm#1248 (16 December 2026): aging model 1.3.0
    ages the four TY2023 Table 1.4 partnership and S corporation rows
    (income and loss of each) by net business income, the series of the
    Historic Table 2 total of the same income, in place of AGI (ruling R6).
    Those four values move; every other value holds. The model's version
    stamp changes the metadata of every aged row. The counts hold: 34,737
    (full f849da149439) and 6,457 (national_state cd15957e187c).

    Measured again for the re-pin to Chronicle b3e7b412 (microcosm#2147):
    tax-exempt interest takes the level of its Table 1.4 rows (chronicle#474),
    so its 2 Historic Table 2 US rows stop binding beside the 2 Table 1.4
    rows, and its 102 state rows and, in full, 858 district rows move by the
    pair's factor. The age 0 population row (chronicle#464, microcosm#1888)
    joins both surfaces: 34,738 (full bea881165cf3) and 6,458 (national_state
    0e77d160e04c).

    Measured again for policyengine-us 2.239.23 (22 December 2026): the engine
    encodes Oregon as an M-CHIP state from 2024, so Oregon's CHIP enrollment
    row leaves both surfaces and no other row moves: 34,737 (full
    8dabea77d5cb) and 6,457 (national_state 961cbfaa6a6c).

    Measured again when that update joined microcosm#2297's fix (23 December
    2026): the Medicaid row that stands in for Rhode Island carries its own
    state's name, so the versions move (full 1dde64c64242, national_state
    7142c569e357) and no count or value does.

    Measured again on 23 December 2026: 87 national rows join both surfaces
    (49 Historic Table 2 deduction bands, 16 charity bands and 8 gift
    comparisons from Table 2.1, 10 rows of Table 1.4 and 4 education credit
    rows). No earlier value moves. Aging model 1.4.0 changes the metadata of
    every aged row."""
    from microcosm.calibrate import TargetRegistry

    registry, surface, _ = pinned_feed_national_state_surface
    assert len(registry.specs) == 34_824
    builder = _load_repo_tool("build_us_fiscal_refresh_release")
    full, _ = builder._select_target_surface(registry.specs, "full")
    assert TargetRegistry(full, country="us").version == "83e1771a534a"
    assert len(surface.specs) == 6_544
    assert surface.version == "0a328c34252f"
    chip = [
        spec
        for spec in surface.specs
        if spec.family == "cms_medicaid"
        and spec.metadata.get("target_role") == "chip_enrollment"
    ]
    assert len(chip) == 31
    assert not [
        spec.name
        for spec in chip
        if spec.metadata.get("state_fips") in _M_CHIP_STATE_FIPS
    ]
    assert not [spec.name for spec in surface.specs if "other_income" in spec.name]
    assert not [
        spec.name
        for spec in surface.specs
        if spec.name.endswith("box_7_social_security_tips.return_count")
    ]
    # The fence drops the return count only: the tips amount row of the same
    # record set still calibrates.
    assert (
        "irs_soi.ty2020.form_w2_social_security_tips.box_7_social_security_tips.amount"
        in {spec.name for spec in surface.specs}
    )


# microcosm#1228: the measure ids Historic Table 2 and the district file use
# for their signed "net income (less loss)" columns, the concept each binds and
# the return line it reports.
_NET_INCOME_LESS_LOSS_CONCEPTS = {
    "schedule_c_income": (
        "business_net_income_less_loss",
        "form_1040_schedule_1_line_3_net_income_less_loss",
    ),
    "partnership_scorp_income": (
        "partnership_and_s_corp_net_income_less_loss",
        "schedule_e_line_32_net_income_less_loss",
    ),
    "rental_royalty_income": (
        "rent_and_royalty_net_income_less_loss",
        "schedule_e_line_26_net_income_less_loss",
    ),
}
_NET_INCOME_LESS_LOSS_MEASURES = {
    f"{stem}_{kind}": (concept, source_concept, kind)
    for stem, (concept, source_concept) in _NET_INCOME_LESS_LOSS_CONCEPTS.items()
    for kind in ("amount", "returns")
}
_ONE_SIDED_INCOME_LEGS = frozenset(
    {
        "business_net_profits",
        "business_net_losses",
        "partnership_and_s_corp_income",
        "partnership_and_s_corp_losses",
        "rent_and_royalty_net_income",
        "rent_and_royalty_net_losses",
    }
)


def _net_income_less_loss_fact(
    measure_id: str,
    value: float,
    *,
    record_set_id: str = "irs_soi.ty2023.historic_table_2.us",
    geography_level: str = "country",
    geography_id: str = "0100000US",
    period: int = 2023,
) -> dict[str, object]:
    return _soi_capital_gains_fact(
        period,
        source_record_id=f"{record_set_id}.all.{measure_id}",
        measure_id=measure_id,
        layout_record_set_id=record_set_id,
        geography_level=geography_level,
        geography_id=geography_id,
        value=value,
    )


def _assert_binds_net_income_less_loss(spec, measure_id: str) -> None:
    concept, source_concept, kind = _NET_INCOME_LESS_LOSS_MEASURES[measure_id]
    metadata = spec.metadata
    assert metadata["source_variable"] == concept
    assert metadata["variable"] == concept
    assert metadata["soi_source_concept"] == source_concept
    assert metadata["base_variable"] == fiscal_targets.SOI_VARIABLE_MAP[concept]
    assert metadata["measure_mode"] == ("indicator_sum" if kind == "returns" else "sum")
    assert spec.hierarchy is not None
    assert spec.hierarchy.category.id == f"irs_soi.{concept}"


def test_net_income_less_loss_rows_bind_signed_concepts() -> None:
    """Historic Table 2 US and state rows and district-file rows of all six
    ids bind the signed concept of their line, at their published value
    (microcosm#1228). A district row of a net loss stays negative."""
    facts = [*packaged_reference_facts()]
    # The crosswalk assigns new source record ids to translated districts.
    # Match by measure and the resulting geography instead.
    expected: dict[tuple[str, str], float] = {}
    for index, measure_id in enumerate(sorted(_NET_INCOME_LESS_LOSS_MEASURES)):
        value = 1_000.0 + index
        rows = (
            ("irs_soi.ty2023.historic_table_2.us", "country", "0100000US"),
            ("irs_soi.ty2023.historic_table_2.state_broad.hi", "state", "0400000US15"),
        )
        for record_set_id, level, geography_id in rows:
            fact = _net_income_less_loss_fact(
                measure_id,
                value,
                record_set_id=record_set_id,
                geography_level=level,
                geography_id=geography_id,
            )
            facts.append(fact)
            expected[measure_id, level] = value
        # The two districts sum to the HT2 state row, so nesting has factor 1.
        first = -250.0 if measure_id.endswith("_amount") else 75.0
        for number, district_value in enumerate((first, value - first), start=1):
            district = _soi_congressional_district_fact(
                measure_id,
                district_value,
                groupby_value_id=f"hi_0{number}",
                geography_id=f"5001700US150{number}",
            )
            facts.append(district)
            expected[measure_id, f"150{number}"] = district_value

    registry = compile_us_fiscal_target_registry(
        facts,
        congressional_district_vintage_crosswalk=_HI_CROSSWALK,
        allow_unaged_dollar_targets=True,
    )

    signed_rows = [
        spec
        for spec in registry.specs
        if spec.metadata.get("source_measure_id") in _NET_INCOME_LESS_LOSS_MEASURES
    ]
    assert len(signed_rows) == len(expected)
    for spec in signed_rows:
        measure_id = spec.metadata["source_measure_id"]
        geography = spec.metadata.get(
            "congressional_district_geoid", spec.metadata["ledger_geography_level"]
        )
        value = expected.pop((measure_id, geography))
        _assert_binds_net_income_less_loss(spec, measure_id)
        assert spec.value == value
        assert spec.signed is (value < 0)
    assert not [
        spec.name
        for spec in registry.specs
        if spec.metadata.get("source_variable") in _ONE_SIDED_INCOME_LEGS
    ]


@pytest.mark.parametrize(
    "record_set_id",
    [
        "irs_soi.ty2023.table_1_4",
        "irs_soi.ty2023.table_1_1",
        "irs_soi.ty2023.itemized_all_returns",
        "irs_soi.ty2023.filing_season_week_47",
        "irs_soi.ty2022.zip_code.all_returns",
        "irs_soi.historic_table_3",
    ],
)
def test_net_income_less_loss_ids_refuse_unreviewed_families(
    record_set_id: str,
) -> None:
    """Table 1.4 splits these lines into one-sided columns, so a
    net-income-(less-loss) id from it, or from any family nobody reviewed,
    refuses the compile instead of binding a signed concept."""
    facts = [
        *packaged_reference_facts(),
        _net_income_less_loss_fact(
            "schedule_c_income_returns", 21_969_832.0, record_set_id=record_set_id
        ),
    ]

    with pytest.raises(
        fiscal_targets.UnregisteredSoiNetIncomeLessLossFamilyError,
        match=re.escape("schedule_c_income_returns"),
    ):
        compile_us_fiscal_target_registry(facts, allow_unaged_dollar_targets=True)


def test_soi_source_family_strips_period_and_district_vintage() -> None:
    family = fiscal_targets._soi_source_family
    assert family("irs_soi.ty2023.table_1_4") == "table_1_4"
    assert family("irs_soi.ty2022.historic_table_2.state_broad.ca") == (
        "historic_table_2"
    )
    assert family("irs_soi.ty2022.historic_table_2.us") == "historic_table_2"
    assert family("irs_soi.historic_table_2.us") == "historic_table_2"
    assert family("irs_soi.ty2023.congressional_district_2022.all_returns") == (
        "congressional_district"
    )
    assert family("irs_soi.ty2026.congressional_district_2024.all_returns") == (
        "congressional_district"
    )
    assert family("irs_soi.ty2023.congressional_district_table_1_4") == (
        "congressional_district_table_1_4"
    )
    assert family("irs_soi") == ""
    assert family("census_acs.acs1_2024.s0101") == ""


def test_net_income_less_loss_binding_depends_only_on_the_family() -> None:
    """Property (microcosm#1228): for any id, tax year and record-set shape,
    a fact binds the signed concept of its line exactly when its record set
    is Historic Table 2 or the district file, and refuses otherwise; the
    count/amount split follows the id."""
    pytest.importorskip("hypothesis")
    from hypothesis import given, settings
    from hypothesis import strategies as st

    families = st.sampled_from(
        [
            "historic_table_2",
            "congressional_district_2022",
            "congressional_district_2024",
            "congressional_district_table_1_4",
            "table_1_4",
            "table_1_1",
            "table_2_1",
            "itemized_all_returns",
            "zip_code",
            "county",
        ]
    )

    @settings(max_examples=200, deadline=None)
    @given(
        measure_id=st.sampled_from(sorted(_NET_INCOME_LESS_LOSS_MEASURES)),
        period=st.integers(min_value=2010, max_value=2035),
        family=families,
        tail=st.sampled_from(["", ".us", ".state_broad.ny", ".all_returns"]),
        dated=st.booleans(),
        value=st.floats(min_value=-1e12, max_value=1e12, allow_nan=False),
    )
    def check(measure_id, period, family, tail, dated, value) -> None:
        record_set_id = (
            f"irs_soi.ty{period}.{family}{tail}" if dated else f"irs_soi.{family}{tail}"
        )
        fact = _net_income_less_loss_fact(
            measure_id, value, record_set_id=record_set_id, period=period
        )
        registered = family == "historic_table_2" or bool(
            re.fullmatch(r"congressional_district(_\d{4})?", family)
        )
        if not registered:
            with pytest.raises(
                fiscal_targets.UnregisteredSoiNetIncomeLessLossFamilyError
            ):
                fiscal_targets._soi_reference_from_fact(fact, target_period=period)
            return
        reference = fiscal_targets._soi_reference_from_fact(fact, target_period=period)
        assert reference is not None
        concept, source_concept, kind = _NET_INCOME_LESS_LOSS_MEASURES[measure_id]
        assert reference.metadata["source_variable"] == concept
        assert reference.metadata["soi_source_concept"] == source_concept
        assert reference.metadata["measure_mode"] == (
            "indicator_sum" if kind == "returns" else "sum"
        )
        assert concept in fiscal_targets.SOI_NET_INCOME_LESS_LOSS_VARIABLES

    check()


def _assert_only_national_business_legs(specs):
    allowed = {
        "business_net_income_amount": "business_net_profits",
        "business_net_income_returns": "business_net_profits",
        "business_net_loss_amount": "business_net_losses",
        "business_net_loss_returns": "business_net_losses",
    }
    for spec in specs:
        concept = spec.metadata.get("source_variable")
        if concept not in _ONE_SIDED_INCOME_LEGS:
            continue
        measure = spec.metadata["source_measure_id"]
        assert allowed.get(measure) == concept, spec.name
        assert spec.name == f"irs_soi.ty2023.table_1_4.all.{measure}"
        assert spec.metadata["ledger_geography_level"] == "country"


@pytest.mark.parametrize("include_business_rows", [False, True])
def test_feed_allows_only_the_four_table_1_4_business_legs(include_business_rows):
    facts = [
        *packaged_reference_facts(),
        _net_income_less_loss_fact("schedule_c_income_amount", 200),
    ]
    if include_business_rows:
        for side in ("income", "loss"):
            for kind in ("amount", "returns"):
                fact = _net_income_less_loss_fact(
                    f"business_net_{side}_{kind}",
                    100,
                    record_set_id="irs_soi.ty2023.table_1_4",
                )
                if kind == "returns":
                    fact["observed_measure"]["unit"] = "count"
                facts.append(fact)
    registry = compile_us_fiscal_target_registry(
        facts, allow_unaged_dollar_targets=True
    )
    _assert_only_national_business_legs(registry.specs)
    legs = [
        spec
        for spec in registry.specs
        if spec.metadata.get("source_variable") in _ONE_SIDED_INCOME_LEGS
    ]
    assert len(legs) == (4 if include_business_rows else 0)
    if legs:
        leg = legs[0]
        with pytest.raises(AssertionError):
            _assert_only_national_business_legs(
                [
                    dataclasses.replace(
                        leg,
                        name=leg.name.replace(".all.", ".band."),
                        hierarchy=None,
                    )
                ]
            )
        with pytest.raises(AssertionError):
            other = {**leg.metadata, "source_variable": "rent_and_royalty_net_losses"}
            _assert_only_national_business_legs(
                [dataclasses.replace(leg, metadata=other)]
            )


def test_pinned_feed_net_income_less_loss_rows_bind_signed_concepts(
    pinned_feed_national_state_surface,
) -> None:
    """Only the six net income less loss measures bind signed concepts.

    They come from Historic Table 2 or the district file. Only the four
    national Table 1.4 business rows may bind one-sided legs of these
    concepts. The national_state surface carries
    the 6 ids x (51 states + the US) = 312 Historic Table 2 rows. The full
    surface adds district rows nested in their states. As a data
    pin (the US row includes territories and other areas, so it is not a law
    for signed amounts), each measure's 51 state rows sum to at most its
    national row."""
    registry, surface, _ = pinned_feed_national_state_surface

    rows = [
        spec
        for spec in registry.specs
        if spec.metadata.get("source_measure_id") in _NET_INCOME_LESS_LOSS_MEASURES
    ]
    for spec in rows:
        _assert_binds_net_income_less_loss(spec, spec.metadata["source_measure_id"])
        assert fiscal_targets._soi_source_family(
            spec.metadata["ledger_layout_record_set_id"]
        ) in {"historic_table_2", "congressional_district"}
    assert {
        spec.name
        for spec in registry.specs
        if spec.metadata.get("source_variable")
        in fiscal_targets.SOI_NET_INCOME_LESS_LOSS_VARIABLES
    } == {spec.name for spec in rows}
    _assert_only_national_business_legs(registry.specs)

    surface_rows = [
        spec
        for spec in surface.specs
        if spec.metadata.get("source_measure_id") in _NET_INCOME_LESS_LOSS_MEASURES
    ]
    assert len(surface_rows) == 312
    assert {
        fiscal_targets._soi_source_family(spec.metadata["ledger_layout_record_set_id"])
        for spec in surface_rows
    } == {"historic_table_2"}
    for measure_id in _NET_INCOME_LESS_LOSS_MEASURES:
        states = [
            spec.value
            for spec in surface_rows
            if spec.metadata["source_measure_id"] == measure_id
            and spec.metadata.get("ledger_geography_level") == "state"
        ]
        (national,) = [
            spec.value
            for spec in surface_rows
            if spec.metadata["source_measure_id"] == measure_id
            and spec.metadata.get("ledger_geography_level") == "country"
        ]
        assert len(states) == 51
        assert math.fsum(states) <= national


@pytest.mark.parametrize(
    ("dimension_id", "value_id", "value_label"),
    [
        (
            "us:statutes/26/62#adjusted_gross_income",
            "under_1",
            "No adjusted gross income",
        ),
        ("us:statutes/26/62#adjusted_gross_income", "all", "All returns, total"),
        ("age", "85_plus", "Age 85 plus"),
    ],
)
def test_pinned_feed_targets_give_each_reviewed_value_one_label(
    pinned_feed_national_state_surface, dimension_id, value_id, value_label
) -> None:
    """Every compiled target that selects one of these dimension values shows
    it under the one wording microcosm#1343 chose. The feed before this re-pin,
    built at Chronicle cf9ece2 (and before that at 51aa40f), labelled each two
    ways: under_1 "No adjusted gross income and deficit" in the
    week-47 filing-season package, all "All returns" in Historic Table 2 and
    Table 1.1, and 85_plus "Age 85 and over" in the national Census PEP
    package."""
    registry, _, _ = pinned_feed_national_state_surface
    labels_by_target = {
        spec.name: dimension.value_label
        for spec in registry.specs
        if spec.hierarchy is not None
        for dimension in spec.hierarchy.dimensions
        if (dimension.id, dimension.value_id) == (dimension_id, value_id)
    }

    assert labels_by_target
    assert {
        name: label for name, label in labels_by_target.items() if label != value_label
    } == {}


_EITC_CHILD_SPLITS = (
    "no_qualifying_children",
    "one_qualifying_child",
    "two_qualifying_children",
    "three_or_more_qualifying_children",
)


@pytest.mark.parametrize(
    ("measure", "active_measure", "factor"),
    [
        ("eitc_total", "total_earned_income_credit_amount", "1.00000001508978"),
        ("eitc_returns", "total_earned_income_credit_returns", "1"),
    ],
)
def test_pinned_feed_eitc_child_total_rows_count_each_split_once(
    pinned_feed_national_state_surface, measure, active_measure, factor
) -> None:
    """The four TY2023 Table 2.5 child splits' all-AGI total rows take one
    factor, Table 2.5's all-returns total over the source total rows
    ($66,270,000,000 / $66,269,999,000; 24,439,936 / 24,439,936), so they sum
    to that total, and the splits' 112 AGI bins do within the rounding of the
    rows. The filing-season rows count a part of a year and bind no target
    (fix 3 of microcosm#1760). The source sum used to count each split's bins
    and total row both, which halved the factor (0.5209 and 0.4877) and
    shipped the total rows at about half their bins."""
    registry, surface, _ = pinned_feed_national_state_surface
    by_name = {spec.name: spec for spec in registry.specs}
    on_surface = {spec.name for spec in surface.specs}
    assert not [
        name for name in by_name if name.startswith("irs_soi.ty2024.filing_season")
    ]
    active = by_name[
        f"irs_soi.ty2023.table_2_5.eitc_all_returns.total.{active_measure}"
    ]
    record_set = "irs_soi.ty2023.table_2_5.eitc_by_agi_children."
    totals = [
        by_name[f"{record_set}{split}.total.{measure}"] for split in _EITC_CHILD_SPLITS
    ]
    bins = [
        spec
        for spec in registry.specs
        if spec.name.startswith(record_set)
        and spec.metadata["source_measure_id"] == measure
        and spec not in totals
    ]

    assert len(bins) == 4 * 28
    assert {spec.name for spec in [*totals, *bins]} <= on_surface
    assert {spec.metadata["uprating_factor"] for spec in totals} == {factor}
    assert {
        spec.metadata["uprating_index_source_record_id"] for spec in [*totals, *bins]
    } == {active.name}
    # A cell ages as its control does, so both sums compare at 2024.
    assert {spec.metadata.get("aging_factor") for spec in [*totals, *bins]} == {
        active.metadata.get("aging_factor")
    }
    assert sum(spec.value for spec in totals) == pytest.approx(active.value, rel=1e-12)
    assert sum(spec.value for spec in bins) == pytest.approx(active.value, rel=1e-6)


def test_pinned_feed_no_district_target_reads_an_excluded_column(
    pinned_feed_facts, pinned_feed_national_state_surface
) -> None:
    """No congressional-district target compiles from a fact that reads a
    column of ``US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS``. Before
    microcosm#1038 the 488 SALT amount specs summed to 1.98x the national
    Historic Table 2 target on the full surface (A18425, state and local
    income taxes) and 488 premium-tax-credit return specs counted
    additional-Medicare-tax payers (N85530). Since the re-pin to Chronicle
    13294b93 the district file reads the listed measures from their own
    columns (A18460 and N18460, the limited deduction of Schedule A line 5e;
    A85770 and N85770, the premium tax credit), so no fact of the pinned feed
    is excluded by its column. The compile deferred the district rows of both
    measures until microcosm#1731; since then the SALT rows compile, 429 of
    each measure, and the premium tax credit's stay deferred: its state rows
    give way to the CMS 2024 ACA rows, so they would have no parent."""
    registry, _, _ = pinned_feed_national_state_surface
    excluded_facts = {
        fiscal_targets._source_record_id(fact)
        for fact in pinned_feed_facts
        if fiscal_targets._is_source_column_concept_exclusion(fact)
    }
    assert not [
        spec.name
        for spec in registry.specs
        if spec.metadata.get("ledger_source_record_id") in excluded_facts
    ]
    excluded = {measure for measure, _ in US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS}
    assert collections.Counter(
        spec.metadata["source_measure_id"]
        for spec in registry.specs
        if spec.metadata.get("source_measure_id") in excluded
        and ".congressional_district_"
        in spec.metadata.get("ledger_layout_record_set_id", "")
    ) == {
        "limited_state_local_taxes_amount": 429,
        "limited_state_local_taxes_returns": 429,
    }
    # The Historic Table 2 rows of the non-PTC excluded measures still compile
    # (stale TY2022 SOI PTC rows are superseded by CMS 2024 OEP annualized APTC
    # outlays under decision d3800 / microcosm#168/#232).
    assert {
        spec.metadata["source_measure_id"]
        for spec in registry.specs
        if spec.metadata.get("source_measure_id") in excluded
        and ".historic_table_2." in spec.metadata.get("ledger_layout_record_set_id", "")
    } == excluded - {"premium_tax_credit_amount", "premium_tax_credit_returns"}


def test_pinned_feed_capital_gains_rows_take_the_table_1_4_level(
    pinned_feed_national_state_surface,
) -> None:
    """The 51 Historic Table 2 state capital-gains rows take their level from
    Table 1.4 ty2023, the concept capital_gains_gross measures, and not from
    the congressional-district US row that shares its period stamp and sorts
    first in the feed (microcosm#1035). The return counts sum to 12,291,490,
    99.2% of the national 12,392,020 target (12,289,836 on the TY2022 state
    rows, as in the Build P release); with the CD row as control they summed
    to 29,599,604. Since the move of the SOI state rows to tax year 2023
    (microcosm#1760) the share total is the TY2023 Historic Table 2 US row."""
    _, surface, _ = pinned_feed_national_state_surface
    expected = {
        "net_capital_gains_returns": (
            "irs_soi.ty2023.table_1_4.all.net_capital_gains_returns",
            "0.420327225166408",
            12_291_490.33755695,
        ),
        "net_capital_gains_amount": (
            "irs_soi.ty2023.table_1_4.all.net_capital_gains_amount",
            "1.02404716379382",
            None,
        ),
    }
    for measure, (control_id, factor, total) in expected.items():
        rows = [
            spec
            for spec in surface.specs
            if ".historic_table_2.state_broad." in spec.name
            and spec.metadata.get("source_measure_id") == measure
        ]
        assert len(rows) == 51
        national = next(spec for spec in surface.specs if spec.name == control_id)
        for spec in rows:
            assert spec.metadata["uprating_index_source_record_id"] == control_id
            assert spec.metadata["soi_share_total_source_record_id"] == (
                f"irs_soi.ty2023.historic_table_2.us.all.{measure}"
            )
            assert spec.metadata["uprating_factor"] == factor
            # The declared concept bridge: a line-7 share of the Schedule D
            # taxable gain (row 1 of microcosm#1760).
            assert (
                "form_1040_capital_gain_or_loss"
                in (spec.metadata["ledger_source_concept"])
            )
        assert "taxable_net_capital_gains" in national.metadata["ledger_source_concept"]
        state_total = sum(spec.value for spec in rows)
        assert state_total < national.value
        if total is not None:
            assert math.isclose(state_total, total, rel_tol=1e-12)


def test_pinned_feed_no_soi_state_family_sums_past_its_national_target(
    pinned_feed_national_state_surface,
) -> None:
    """Invariant: the states partition the nation (HT2 state rows omit only
    other areas and Puerto Rico), so on national_state no SOI state family may
    sum past every national target of the same model quantity and filters.
    Before microcosm#1035 the capital_gains_gross return counts, one of the 63
    compared families, summed to 2.39x theirs. The re-pin to Chronicle
    13294b93 adds the QBI deduction's two families (Historic Table 2 US and
    state rows), so 65 are compared. Since the re-pin to Chronicle e24e290e
    (microcosm#1760) a universe counts only through its mask, so the state
    families of the charitable deduction, SALT and real estate taxes are
    compared with Table 2.1, their national control: 67. Since 7 December
    2026 the filer count's state rows bind, and compare with its US row: 68.
    Since the move of the SOI state rows to tax year 2023 (microcosm#1760) the
    state AGI-band package splits the top band of taxable interest at $1
    million, as the Historic Table 2 US rows do, so the return counts and
    amounts of the two bands compare: 72. The merge of microcosm#1905 takes
    the two premium tax credit families out: 70. Fix 3 of microcosm#1760
    gives the earned income credit the level of Table 2.5, and a filter of
    ``all`` no longer keys a family apart, so the two credit families compare
    with Table 2.5 and the two taxable-interest families with their Table
    4.3 control: 72. Since microcosm#1731 the state family of the returns
    with itemized deductions compares with its Table 2.1 control, at 0.9982:
    73. Some quantities still carry two national rows a few percent apart,
    so the bound is the larger of them."""
    _, surface, _ = pinned_feed_national_state_surface
    quantity = _soi_quantity

    national: dict[tuple[object, ...], list[float]] = {}
    states: dict[tuple[object, ...], float] = {}
    for spec in surface.specs:
        if spec.family != "irs_soi":
            continue
        if spec.metadata.get("state_fips"):
            states[quantity(spec)] = states.get(quantity(spec), 0.0) + spec.value
        else:
            national.setdefault(quantity(spec), []).append(spec.value)
    compared = {key: total for key, total in states.items() if key in national}
    assert len(compared) == 73
    assert {
        key[:2]: total / max(national[key])
        for key, total in compared.items()
        if total > max(national[key])
    } == {}


def _soi_quantity(spec) -> tuple[object, ...]:
    """The model quantity and filters an SOI target constrains."""
    metadata = spec.metadata
    return (
        metadata.get("variable"),
        metadata.get("measure_mode"),
        metadata.get("agi_lower_bound"),
        metadata.get("agi_upper_bound"),
        metadata.get("filing_status"),
        # The return universe counts only through the mask it implies
        # (microcosm#1760): Table 2.1's itemized returns and a Schedule A item
        # over all returns both carry itemized_only, so they are compared.
        metadata.get("itemized_only"),
        # A filter of ``all`` restricts nothing (fix 3 of microcosm#1760):
        # Table 2.5 names the child count ``all`` where Historic Table 2
        # names the filing status ``all``.
        tuple(
            sorted(
                (key, value)
                for key, value in metadata.items()
                if key.startswith("ledger_filter_")
                and str(value).strip().lower() not in ("", "all")
            )
        ),
    )


def _is_congressional_district_file_spec(spec) -> bool:
    return (
        fiscal_targets._soi_record_set_family(
            spec.metadata.get("ledger_layout_record_set_id", "")
        )
        == "congressional_district"
    )


def test_pinned_feed_congressional_district_capital_gains_nest_in_the_table_1_4_level(
    pinned_feed_national_state_surface,
) -> None:
    """On the full surface the district file's capital-gains rows nest in
    their Historic Table 2 state rows, which row 1 put at the Table 1.4
    ty2023 level (microcosm#1038, microcosm#1760). Each block adds up to its
    state row and takes the state row's control and period. The seven seats
    of the seven states that are at-large on the source plan (the 118th
    Congress's, since the move to tax year 2023) leave, and their state rows
    bind: 429 district rows of the returns, in 44 states. The amount rows of
    Arkansas and Iowa leave too, because the factor of each state is outside
    the bridge's band around the median: 421 rows, in 42 states. The
    districts sum to 0.974 of the Table 1.4 returns and 0.948 of the amount:
    the rest is in the states without district rows and in the returns that
    the HT2 state rows leave out of the US row. Before the one call the
    file's rows were shares of the file's own total times the control, and
    on the c5e5bf8 feed they shipped as line-7 levels, 2.41x the returns
    control."""
    registry, _, _ = pinned_feed_national_state_surface
    specs = {spec.name: spec for spec in registry.specs}
    for measure, control_id, row_count, state_count, share in (
        (
            "net_capital_gains_returns",
            "irs_soi.ty2023.table_1_4.all.net_capital_gains_returns",
            429,
            44,
            0.9735,
        ),
        (
            "net_capital_gains_amount",
            "irs_soi.ty2023.table_1_4.all.net_capital_gains_amount",
            421,
            42,
            0.9477,
        ),
    ):
        rows = [
            spec
            for spec in registry.specs
            if spec.metadata.get("source_measure_id") == measure
            and _is_congressional_district_file_spec(spec)
        ]
        assert collections.Counter(
            spec.metadata["ledger_geography_level"] for spec in rows
        ) == {"congressional_district": row_count}
        blocks: dict[str, list] = collections.defaultdict(list)
        for spec in rows:
            blocks[spec.metadata["cross_grain_parent"]].append(spec)
        assert len(blocks) == state_count
        for parent_name, children in blocks.items():
            parent = specs[parent_name]
            assert parent.metadata["ledger_geography_level"] == "state"
            assert (
                fiscal_targets._soi_record_set_family(
                    parent.metadata["ledger_layout_record_set_id"]
                )
                == "historic_table_2"
            )
            assert parent.metadata["uprating_index_source_record_id"] == control_id
            assert math.isclose(
                math.fsum(child.value for child in children),
                parent.value,
                rel_tol=1e-9,
            )
            for child in children:
                for key in (
                    "uprating_index_source_record_id",
                    "uprating_to_period",
                    "aging_factor",
                ):
                    assert child.metadata[key] == parent.metadata[key]
        total = math.fsum(spec.value for spec in rows)
        assert round(total / specs[control_id].value, 4) == share


def test_pinned_feed_no_congressional_district_family_sums_past_its_national_target(
    pinned_feed_national_state_surface,
) -> None:
    """Invariant: the congressional-district file covers a subset of returns
    (no Puerto Rico or other areas, ZIP-unmatched returns dropped), so on the
    full surface none of its families (its US row, its states, or its
    districts) may sum past every national non-district target of the same
    model quantity and filters. Before microcosm#1038 three of 38 compared
    families did: capital-gains returns at 2.41x, the SALT amount at 1.98x
    (read from the uncapped income-tax column A18425) and the capital-gains
    amount at 1.198x.

    The band is two-sided. Coverage (0.92-0.99 of Historic Table 2) keeps
    every compared family above 0.85 of its national target on this feed
    (lowest: rental and royalty income, 0.947; highest: the real estate
    taxes amount, 0.988), so a family below that has lost rows or reads
    another concept; each compared family must also keep its district rows.
    51 of the 59 families have a national comparator on this surface; the
    eight EITC families by number of children are compared under other keys
    or not at all. Since microcosm#1731 the ten measures that left the
    deferred register compare too, between 0.976 (the taxable income amount)
    and 0.988 (41 of 49 before; the EITC claims were the highest, 0.987).
    Since the re-pin to Chronicle
    13294b93 the file has no state or US rows of its own (chronicle#451), and
    its newly read measures are deferred (microcosm#1760). Since the re-pin
    to e24e290e a universe counts through the mask it implies, so the
    charitable deduction compares with its Table 2.1 row (itemized returns),
    as the state-sum test below does. Since the one call of microcosm#1760
    each district row nests in its state row. Since 7 December 2026 the
    compile keeps the filer count's state and US rows, so its district rows
    nest too, and its family compares with its US row. The TY2023 district
    file has no EITC amount, so the move to tax year 2023 (microcosm#1760)
    took one family from each count. Since fix 3 of microcosm#1760 a filter
    of ``all`` keys no family apart, so the EITC claims compare with Table
    2.5 and the two taxable-interest families with their Table 4.3 control:
    41 of the 49, and 51 of the 59 since microcosm#1731. The district file's
    AGI classes from $100,000 up (microcosm#1731) add six families, three
    classes of returns and of AGI, which no national row of their class
    compares: 51 of 65. The returns with itemized deductions (microcosm#1731)
    add one family, which compares with its Table 2.1 control at 0.984: 52
    of 66."""
    registry, _, _ = pinned_feed_national_state_surface
    builder = _load_repo_tool("build_us_fiscal_refresh_release")
    full, _ = builder._select_target_surface(registry.specs, "full")

    national: dict[tuple[object, ...], list[float]] = {}
    district_file: dict[tuple[object, ...], dict[str, float]] = {}
    for spec in full:
        if spec.family != "irs_soi":
            continue
        level = spec.metadata.get("ledger_geography_level")
        if _is_congressional_district_file_spec(spec):
            sums = district_file.setdefault(_soi_quantity(spec), {})
            sums[level] = sums.get(level, 0.0) + spec.value
        elif level == "country":
            national.setdefault(_soi_quantity(spec), []).append(spec.value)
    compared = {key: sums for key, sums in district_file.items() if key in national}
    assert (len(district_file), len(compared)) == (66, 52)
    assert {level for sums in district_file.values() for level in sums} == {
        "congressional_district"
    }
    assert {
        (key[:2], level): round(total / max(national[key]), 4)
        for key, sums in compared.items()
        for level, total in sums.items()
        if not 0.85 * max(national[key]) <= total <= max(national[key]) * (1 + 1e-9)
    } == {}


_W2_TIPS_AMOUNT = (
    "irs_soi.ty{year}.form_w2_social_security_tips.box_7_social_security_tips.amount"
)


def test_pinned_feed_restamp_register_matches_the_feed(pinned_feed_facts) -> None:
    """Every observation fact the pinned feed stamps later than its artifact's
    year belongs to a reviewed register entry, and every entry still matches
    the feed. The re-pin to Chronicle 13294b93 (microcosm#1760), where every
    package stamps its own tax year (chronicle#117), left no restamped fact,
    so the register is empty."""
    from microcosm.build.us_runtime.source_vintage import (
        US_RESTAMPED_SOURCE_PACKAGES,
        detect_restamped_facts,
        source_vintage_corrections,
    )

    assert detect_restamped_facts(pinned_feed_facts) == ()
    assert US_RESTAMPED_SOURCE_PACKAGES == {}
    assert len(source_vintage_corrections(pinned_feed_facts)) == 0


def test_pinned_feed_w2_tips_amount_ages_from_tax_year_2020(
    pinned_feed_facts, pinned_feed_national_state_surface
) -> None:
    """The route-A tips target is the ty2020 row. It ages from 2020 on the
    chained SOI wages bridge. Until the re-pin to Chronicle 13294b93 the feed
    held it as a ty2023 row, the TY2020 cell restamped, and the compile read
    it at 2020 (microcosm#1030); the value is the same. Aged from the stamp
    (the direct 2023 CBO ratio) it was $28.28B, 17.5% lower."""
    from microcosm.build.us_runtime.target_aging import (
        _cbo_projection_series,
        _soi_national_chain_series,
    )

    _, surface, _ = pinned_feed_national_state_surface
    spec = _aged_spec_by_source_record_id(surface, _W2_TIPS_AMOUNT.format(year=2020))
    wages = _cbo_projection_series(pinned_feed_facts)["wages_and_salaries"]
    soi_wages = _soi_national_chain_series(pinned_feed_facts)["wages_and_salaries"]
    factor = (soi_wages[2023][0] / soi_wages[2020][0]) * (
        wages[2024][0] / wages[2023][0]
    )
    assert spec.metadata["ledger_fact_period"] == "2020"
    assert spec.metadata["source_period"] == "2020"
    assert "source_vintage_stamped_period" not in spec.metadata
    assert spec.metadata["aging_factor_source"].startswith(
        "chained:irs_soi.ty2023.table_1_4.all.wages_salaries_amount+"
    )
    assert float(spec.metadata["aging_factor"]) == pytest.approx(factor, rel=1e-12)
    assert spec.value == pytest.approx(26_786_522_000 * factor, rel=1e-12)
    assert spec.value == pytest.approx(34_287_530_779, abs=1)


def test_pinned_feed_corrects_the_translated_congressional_district_specs(
    pinned_feed_national_state_surface,
) -> None:
    """Until the re-pin to Chronicle 13294b93 most source-vintage corrections
    landed on congressional-district facts that the vintage crosswalk re-keys
    (``current_cd.*``), which the feed stamped ty2023. The feed there stamps
    them with the file's own tax year, so no spec carries a correction, and
    every district spec reads that year or, as an aged share, the control's
    period (microcosm#1040, microcosm#1760). The year is TY2023 since the
    move of the SOI district rows to tax year 2023, and TY2022 before it."""
    registry, _, _ = pinned_feed_national_state_surface
    # irs_soi.ty2023.congressional_district_2023.all_returns -> "2023".
    file_year = SOI_CONGRESSIONAL_DISTRICT_RECORD_SET_ID.split(".")[1].removeprefix(
        "ty"
    )
    assert not [
        spec.name
        for spec in registry.specs
        if "source_vintage_correction" in spec.metadata
    ]
    assert not [
        spec.name
        for spec in registry.specs
        if "uprating_from_period_vintage_stamped_period" in spec.metadata
        or "uprating_index_source_vintage_correction" in spec.metadata
    ]
    assert all(
        spec.metadata["source_period"] == file_year
        or (
            "uprating_factor" in spec.metadata
            and spec.metadata["source_period"] == spec.metadata["uprating_to_period"]
        )
        for spec in registry.specs
        if ".current_cd." in spec.metadata["ledger_source_record_id"]
    )


def test_pinned_feed_rebased_specs_read_restamped_inputs_at_their_data_year(
    pinned_feed_facts, pinned_feed_national_state_surface
) -> None:
    """Every spec rebased onto a restamped control inherits the control's data
    year, and every restamped spec that was rebased is a share of a restamped
    total of its own package, stamp and data year: its share is read at the
    data year while aging still starts at the control's period. On this feed
    the 60 Historic Table 2 capital-gains return counts rebase onto the
    congressional-district US row (TY2022 stamped ty2023) and land at 2022;
    counts never age, so no value moves. The test names no control, so it
    holds whichever control the capital-gains rebase picks, including a
    concept rule that never picks the district row (microcosm#1036), and with
    district rows rebased as shares of that row (microcosm#1040). Since the
    re-pin to Chronicle 13294b93 no fact is restamped, so it holds with no
    correction to read (microcosm#1760)."""
    from microcosm.build.us_runtime.source_vintage import source_vintage_corrections

    registry, _, _ = pinned_feed_national_state_surface
    corrections = source_vintage_corrections(pinned_feed_facts)
    rebased = [spec for spec in registry.specs if "uprating_factor" in spec.metadata]
    assert rebased
    for spec in rebased:
        metadata = spec.metadata
        control = corrections.get(metadata.get("uprating_index_source_record_id", ""))
        if control is None:
            assert "uprating_index_source_vintage_correction" not in metadata
        else:
            assert metadata["uprating_to_period"] == str(control.data_year)
            assert metadata["uprating_index_source_period"] == str(control.data_year)
            assert metadata["uprating_index_source_vintage_stamped_period"] == str(
                control.stamped_year
            )
        if "source_vintage_correction" not in metadata:
            assert "uprating_from_period_vintage_stamped_period" not in metadata
            continue
        total = corrections[metadata["soi_share_total_source_record_id"]]
        assert metadata["source_vintage_correction"] == total.label
        assert metadata["uprating_from_period"] == str(total.data_year)
        assert metadata["uprating_from_period_vintage_stamped_period"] == str(
            total.stamped_year
        )
        assert (
            metadata["uprating_to_period"] == metadata["uprating_index_source_period"]
        )


def test_reviewed_zero_support_facts_are_not_active_targets() -> None:
    excluded_source_record_id = (
        "hhs_acf_tanf.fy2024.cash_assistance.ar."
        "basic_assistance_excluding_relative_foster_care_and_adoption_guardianship."
        "all_funds"
    )
    control_source_record_id = (
        "hhs_acf_tanf.fy2024.cash_assistance.ca."
        "basic_assistance_excluding_relative_foster_care_and_adoption_guardianship."
        "all_funds"
    )
    facts = [
        *packaged_reference_facts(),
        _dynamic_ledger_fact(
            source_record_id=excluded_source_record_id,
            source_name="hhs_acf_tanf",
            measure_id="all_funds",
            value=123_000_000,
            geography_level="state",
            geography_id="0400000US05",
            groupby_value_id="ar",
        ),
        _dynamic_ledger_fact(
            source_record_id=control_source_record_id,
            source_name="hhs_acf_tanf",
            measure_id="all_funds",
            value=456_000_000,
            geography_level="state",
            geography_id="0400000US06",
            groupby_value_id="ca",
        ),
    ]

    registry = compile_us_fiscal_target_registry(
        facts, allow_unaged_dollar_targets=True
    )

    by_source_record_id = {
        spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs
    }
    assert excluded_source_record_id in US_FISCAL_TARGET_SUPPORT_EXCLUSIONS
    assert excluded_source_record_id not in by_source_record_id
    assert control_source_record_id in by_source_record_id
    control = by_source_record_id[control_source_record_id]
    assert control.family == "hhs_acf_tanf"
    assert control.metadata["target_role"] == "tanf_total"
    assert control.metadata["base_variable"] == "tanf"
    assert control.metadata["state_fips"] == "06"
    assert control.value == 456_000_000


def test_target_registry_is_identical_across_artifact_record_counts() -> None:
    facts = [
        *packaged_reference_facts(),
        _soi_congressional_district_fact(
            "return_count",
            100_000,
            groupby_value_id="hi_01",
            geography_id="5001700US1501",
        ),
        _soi_congressional_district_fact(
            "return_count",
            215_360,
            groupby_value_id="hi_02",
            geography_id="5001700US1502",
        ),
        _soi_congressional_district_fact(
            "return_count",
            315_360,
            groupby_value_id="hi_total",
            geography_level="state",
            geography_id="0400000US15",
        ),
    ]
    artifact_record_counts = {"sparse": 57_240, "dense": 337_704}

    registries = {
        artifact_scale: compile_us_fiscal_target_registry(
            facts,
            congressional_district_vintage_crosswalk=_HI_CROSSWALK,
            allow_unaged_dollar_targets=True,
        )
        for artifact_scale, _record_count in artifact_record_counts.items()
    }

    assert registries["sparse"].specs == registries["dense"].specs
    assert registries["sparse"].version == registries["dense"].version
    assert any(
        spec.metadata.get("ledger_geography_level") == "congressional_district"
        for spec in registries["sparse"].specs
    )
    # No knob reads the artifact's record count. student_loan_targets says
    # whether the build carries the SCF education-debt columns the FSA
    # family binds (microcosm#1074), and attainment_targets whether it
    # carries the attainment class the S1501 cells bind (microcosm#297); both
    # are independent of artifact scale. The CMS 2024 OEP ACA rows always
    # supersede the stale TY2022 SOI PTC rows: microcosm#1994 removed the
    # argument that kept them, which no build passed after microcosm#1720.
    # county_facts are the rows of the pinned county facts file, which only a
    # county run passes (microcosm#1760); they are the same at every scale.
    # population_ladder is the PUMA ladder's populations, which a local run
    # passes (microcosm#1760, decision 4); the ladder is the same at every
    # scale too.
    assert set(inspect.signature(compile_us_fiscal_target_registry).parameters) == {
        "facts",
        "target_period",
        "congressional_district_vintage_crosswalk",
        "age_targets",
        "allow_unaged_dollar_targets",
        # microcosm#1528: a fence on one record-set family, not a scale knob.
        "state_age_band_targets",
        # microcosm#1731: likewise, the ACS S0101 district age bands.
        "district_age_band_targets",
        "student_loan_targets",
        "attainment_targets",
        "county_facts",
        "population_ladder",
    }


def test_state_level_snap_benefits_fact_compiles_to_state_hard_target() -> None:
    california_source_record_id = (
        "usda_snap.fy2024.state_benefits.wro.ca.total_benefits"
    )
    guam_source_record_id = "usda_snap.fy2024.state_benefits.wro.gu.total_benefits"
    facts = [
        *packaged_reference_facts(),
        _dynamic_ledger_fact(
            source_record_id=california_source_record_id,
            source_name="usda_snap",
            measure_id="total_benefits",
            value=12_000_000_000,
            geography_level="state",
            geography_id="0400000US06",
            groupby_value_id="ca",
        ),
        _dynamic_ledger_fact(
            source_record_id=guam_source_record_id,
            source_name="usda_snap",
            measure_id="total_benefits",
            value=250_000_000,
            geography_level="state",
            geography_id="0400000US66",
            groupby_value_id="gu",
        ),
    ]

    registry = compile_us_fiscal_target_registry(facts)

    by_source_record_id = {
        spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs
    }
    assert california_source_record_id in by_source_record_id
    california = by_source_record_id[california_source_record_id]
    assert california.family == "usda_snap"
    assert california.metadata["target_role"] == "snap_total"
    assert california.metadata["base_variable"] == "snap"
    assert california.metadata["state_fips"] == "06"
    assert california.value == 12_000_000_000
    # Guam has no PolicyEngine state FIPS, so the row must not become a target.
    assert guam_source_record_id not in by_source_record_id


def test_weight_dependent_medicaid_spending_is_validation_only() -> None:
    source_record_id = (
        "cms_nhe.cy2024.medicaid_title_xix_expenditures."
        "medicaid_title_xix.expenditure_amount"
    )
    facts = [
        *packaged_reference_facts(),
        _dynamic_ledger_fact(
            source_record_id=source_record_id,
            source_name="cms_nhe",
            measure_id="expenditure_amount",
            groupby_value_id="medicaid_title_xix",
            value=931_692_000_000,
        ),
    ]

    registry = compile_us_fiscal_target_registry(
        facts, allow_unaged_dollar_targets=True
    )

    by_source_record_id = {
        spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs
    }
    assert source_record_id not in by_source_record_id


def test_jct_tax_expenditure_references_are_simple_income_tax_reforms() -> None:
    assert len(US_JCT_TAX_EXPENDITURE_REFORMS) == len(
        REFERENCE_JCT_TAX_EXPENDITURE_TARGETS
    )
    by_variable = {
        spec.neutralized_variable: spec for spec in US_JCT_TAX_EXPENDITURE_REFORMS
    }
    assert {
        variable: spec.target_name for variable, spec in by_variable.items()
    } == REFERENCE_JCT_TAX_EXPENDITURE_TARGETS
    for spec in US_JCT_TAX_EXPENDITURE_REFORMS:
        assert isinstance(spec, SimpleTaxExpenditureReform)
        assert spec.measure == spec.target_name
        assert spec.kind == "neutralize_variable"
        assert spec.output_variable == "income_tax"
        assert spec.matrix_row == "reform_minus_baseline_income_tax"
        assert spec.neutralized_variable


def test_jct_mortgage_reform_neutralizes_only_the_mortgage_component() -> None:
    mortgage_target = (
        "jct.tax_expenditures.fy2024.deductible_mortgage_interest.revenue_loss"
    )
    reform = next(
        spec
        for spec in US_JCT_TAX_EXPENDITURE_REFORMS
        if spec.target_name == mortgage_target
    )

    assert reform.neutralized_variable == "deductible_mortgage_interest"
    assert reform.neutralized_variable != "interest_deduction"


def test_jct_reform_objects_satisfy_their_own_coverage_requirement() -> None:
    for spec in US_JCT_TAX_EXPENDITURE_REFORMS:
        result = target_profile_coverage_gate([spec], [spec.coverage_requirement()])
        assert result.passed


def test_jct_obbba_no_tax_facts_do_not_compile_at_the_2024_target_period() -> None:
    # The JCX-35-25 no-tax anchors (ledger jct-obbba-revenue-estimates-2025,
    # microcosm#451 items 3-4) ride the feed ahead of any binding: both
    # provisions are effective tyba 12/31/24, so a neutralize-variable
    # income-tax delta is structurally zero at 2024 law and the facts must
    # stay out of the compiled registry until a build targets TY2025-TY2028
    # law. Their live surfaces today are the 2026-law reform-coverage probes
    # and the fenced parity reviewed-exclusion for jct.obbba_title_vii.
    overtime_fact = _dynamic_ledger_fact(
        source_record_id=(
            "jct.obbba_title_vii.fy2026.no_tax_on_overtime.revenue_effect"
        ),
        source_name="jct",
        measure_id="revenue_effect",
        value=-32_806_000_000,
        period_value=2026,
        groupby_dimension="jct.provision",
        groupby_value_id="no_tax_on_overtime",
        layout_record_set_id="jct.obbba_title_vii.fy2026",
    )
    tips_fact = _dynamic_ledger_fact(
        source_record_id="jct.obbba_title_vii.fy2026.no_tax_on_tips.revenue_effect",
        source_name="jct",
        measure_id="revenue_effect",
        value=-10_121_000_000,
        period_value=2026,
        groupby_dimension="jct.provision",
        groupby_value_id="no_tax_on_tips",
        layout_record_set_id="jct.obbba_title_vii.fy2026",
    )
    registry = compile_us_fiscal_target_registry(
        [*packaged_reference_facts(), overtime_fact, tips_fact]
    )

    assert not [spec for spec in registry.specs if "obbba_title_vii" in spec.name]


def test_locked_policyengine_us_pin_guards_the_obbba_window_premise() -> None:
    # Companion to the engine-gated window test above, enforced in the BASE
    # environment (mandatory CI installs no engine extra, so that test skips
    # there). The window premise was verified against policyengine-us
    # 2.2.1, and uv.lock is the only door a different engine can enter
    # mandatory CI through — so pin it here. Bumping the engine must move
    # this pin in the same change, after re-running
    # test_obbba_no_tax_channels_are_absent_from_2024_law_deduction_lists in
    # a [us]-extra environment to re-verify the TY2025-TY2028 window
    # (re-verified on policyengine-us 2.145.3 on 2026-11-17, on 2.239.23 on
    # 2026-12-22 and on 2.247.2 on 2026-12-23).
    lock_text = (_TEST_PATHS.repository / "uv.lock").read_text()
    versions = re.findall(r'name = "policyengine-us"\nversion = "([^"]+)"', lock_text)
    assert versions == ["2.247.2"], versions


def test_us_fiscal_target_references_pass_issue_40_coverage_gate() -> None:
    result = target_profile_coverage_gate(
        complete_coverage_targets(),
        US_FISCAL_TARGET_COVERAGE_REQUIREMENTS,
    )
    assert result.passed


def test_us_fiscal_target_references_cover_reference_program_surface() -> None:
    roles = {
        (target.get("metadata") or {}).get("target_role")
        for target in complete_coverage_targets()
        if isinstance(target, dict)
    }
    assert REFERENCE_PROGRAM_TARGET_ROLES <= roles


def test_medicaid_chip_enrollment_reference_uses_medicaid_and_chip_support() -> None:
    medicaid_chip_source_record_id = (
        "cms_medicaid.fy2024.us.total_medicaid_chip_enrollment"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *[
                _ledger_fact_for_reference(reference, value=index + 1)
                for index, reference in enumerate(US_FISCAL_TARGET_REFERENCES)
            ],
            {
                "label": "Test Medicaid and CHIP enrollment",
                "lineage": {
                    "source_record_id": medicaid_chip_source_record_id,
                },
                "value": 90_000_000,
                "period": {"value": 2024},
                "geography": {
                    "level": "country",
                    "id": "0100000US",
                    "name": "United States",
                },
                "aggregation": {"method": "sum"},
                "layout": {"measure_id": "total_medicaid_chip_enrollment"},
                "observed_measure": {
                    "source_name": "cms_medicaid",
                    "source_measure_id": "total_medicaid_chip_enrollment",
                },
            },
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    spec = specs[medicaid_chip_source_record_id]
    assert spec.family == "cms_medicaid"
    assert spec.metadata["target_role"] == "medicaid_chip_enrollment"
    assert spec.metadata["base_variables"] == "medicaid_enrolled,chip_enrolled"
    assert "base_variable" not in spec.metadata


def test_chip_enrollment_target_is_derived_from_medicaid_split_controls() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _cms_medicaid_enrollment_fact(
                "2024-12",
                value=80_000_000,
                measure_id="total_medicaid_enrollment",
            ),
            _cms_medicaid_enrollment_fact(
                "2024-12",
                value=90_000_000,
            ),
        ]
    )

    specs = {spec.name: spec for spec in registry.specs}
    spec = specs["cms_medicaid.month2024_12.us.total_chip_enrollment"]
    assert spec.family == "cms_medicaid"
    assert spec.value == 10_000_000
    assert spec.metadata["target_role"] == "chip_enrollment"
    assert spec.metadata["base_variable"] == "chip_enrolled"
    assert spec.metadata["measure_mode"] == "indicator_sum"
    assert spec.metadata["source_measure_id"] == "derived_total_chip_enrollment"
    assert spec.metadata["derived_operation"] == (
        "medicaid_chip_enrollment_minus_medicaid_enrollment"
    )
    assert spec.metadata["derived_source_record_ids"] == (
        "cms_medicaid.month2024_12.us.total_medicaid_chip_enrollment,"
        "cms_medicaid.month2024_12.us.total_medicaid_enrollment"
    )
    # The derived row is at the level of the rows it comes from: every
    # compiled target names a level (the compile's level contract).
    assert spec.metadata["ledger_geography_level"] == "country"


def test_state_chip_enrollment_target_is_derived_from_state_controls() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _cms_medicaid_enrollment_fact(
                "2024-12",
                value=1_000_000,
                measure_id="total_medicaid_enrollment",
                geography_level="state",
                geography_id="0400000US48",
                geography_slug="tx",
            ),
            _cms_medicaid_enrollment_fact(
                "2024-12",
                value=1_150_000,
                geography_level="state",
                geography_id="0400000US48",
                geography_slug="tx",
            ),
        ]
    )

    specs = {spec.name: spec for spec in registry.specs}
    spec = specs["cms_medicaid.month2024_12.tx.total_chip_enrollment"]
    assert spec.family == "cms_medicaid"
    assert spec.value == 150_000
    assert spec.metadata["target_role"] == "chip_enrollment"
    assert spec.metadata["base_variable"] == "chip_enrolled"
    assert spec.metadata["state_fips"] == "48"
    assert spec.metadata["derived_source_record_ids"] == (
        "cms_medicaid.month2024_12.tx.total_medicaid_chip_enrollment,"
        "cms_medicaid.month2024_12.tx.total_medicaid_enrollment"
    )
    assert spec.metadata["ledger_geography_level"] == "state"


def test_the_compile_checks_every_target_level_as_its_last_step(monkeypatch) -> None:
    """The level contract of the compile (microcosm#1728): the compile gives
    its finished registry to ``require_declared_us_target_levels``, and a
    refusal there stops the compile. The compile is the first step of a
    build, so a target at an undeclared level costs no compute."""

    from microcosm.build.us_runtime import fiscal_targets
    from microcosm.build.us_runtime.target_sets import us_target_set_declarations
    from microcosm.calibrate.target_sets import TargetLevelError

    facts = [
        *packaged_reference_facts(),
        _cms_medicaid_enrollment_fact(
            "2024-12",
            value=1_000_000,
            measure_id="total_medicaid_enrollment",
            geography_level="state",
            geography_id="0400000US48",
            geography_slug="tx",
        ),
        _cms_medicaid_enrollment_fact(
            "2024-12",
            value=1_150_000,
            geography_level="state",
            geography_id="0400000US48",
            geography_slug="tx",
        ),
    ]
    checked = []
    real_check = fiscal_targets.require_declared_us_target_levels

    def recording_check(specs):
        checked.append(tuple(specs))
        real_check(specs)

    monkeypatch.setattr(
        fiscal_targets, "require_declared_us_target_levels", recording_check
    )
    registry = compile_us_fiscal_target_registry(facts)

    # One check, on the registry that the compile returns: no step after it
    # adds or changes a target.
    assert checked == [tuple(registry.specs)]
    rule = us_target_set_declarations().level_rule
    assert registry.specs and {rule.level_of(spec) for spec in registry.specs} <= (
        rule.values
    )

    # A row at a level that the rule does not declare: the check names the
    # family and the level, and the compile does not return.
    territory = dataclasses.replace(
        registry.specs[0],
        metadata={**registry.specs[0].metadata, "ledger_geography_level": "territory"},
    )
    with pytest.raises(TargetLevelError) as refusal:
        real_check([*registry.specs[1:], territory])
    assert (
        f"- family {territory.family!r}, the level 'territory' is not a declared "
        f"level: 1 target(s) ({territory.name!r})" in str(refusal.value)
    )

    def refusing_check(specs):
        raise TargetLevelError("a target at an undeclared level")

    monkeypatch.setattr(
        fiscal_targets, "require_declared_us_target_levels", refusing_check
    )
    with pytest.raises(TargetLevelError, match="a target at an undeclared level"):
        compile_us_fiscal_target_registry(facts)


def test_m_chip_state_chip_enrollment_target_is_not_derived() -> None:
    """An M-CHIP state has no statewide separate CHIP program for children, so
    the combined-minus-medicaid fallback must not emit a target for it
    (PolicyEngine/microcosm#321)."""
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _cms_medicaid_enrollment_fact(
                "2024-12",
                value=1_000_000,
                measure_id="total_medicaid_enrollment",
                geography_level="state",
                geography_id="0400000US06",
                geography_slug="ca",
            ),
            _cms_medicaid_enrollment_fact(
                "2024-12",
                value=1_150_000,
                geography_level="state",
                geography_id="0400000US06",
                geography_slug="ca",
            ),
        ]
    )

    derived = [
        spec.name for spec in registry.specs if "ca.total_chip_enrollment" in spec.name
    ]
    assert derived == []


@pytest.mark.parametrize(
    ("target_period", "selected_month"), [(2024, "2024_12"), (2025, "2025_12")]
)
def test_direct_m_chip_state_chip_rows_never_compile(
    target_period, selected_month
) -> None:
    """The 2026-09-18 feed re-pin added direct CMS total_chip_enrollment rows
    for exactly the M-CHIP states, and a direct row compiles to the same
    chip_enrolled role the #321 derivation skip guards, so the fence leaked
    (microcosm#956). The rule drops the row whichever month wins
    latest-vintage selection: 2024-12 at a 2024 build, 2025-12 at 2025. OR
    is in the set since policyengine-us 2.239.23, which covers its children
    through Medicaid from 2024. TX, a separate-CHIP state, keeps its row.
    Facts use the pinned feed's id and layout
    (``...state_enrollment.<st>.total_chip_enrollment``)."""
    states = {"ca": "06", "oh": "39", "or": "41", "tx": "48"}
    facts = [
        *packaged_reference_facts(),
        *(
            _cms_state_enrollment_fact(
                month,
                state=state,
                state_fips=state_fips,
                value=100_000 + index,
            )
            for index, (state, state_fips) in enumerate(states.items())
            for month in ("2024-12", "2025-12")
        ),
    ]
    registry = compile_us_fiscal_target_registry(
        facts, target_period=target_period, allow_unaged_dollar_targets=True
    )

    chip = {
        spec.metadata["ledger_source_record_id"]: spec
        for spec in registry.specs
        if spec.metadata.get("target_role") == "chip_enrollment"
    }
    assert set(chip) == {
        f"cms_medicaid.month{selected_month}.state_enrollment.tx.total_chip_enrollment"
    }
    (tx,) = chip.values()
    assert tx.metadata["state_fips"] == "48"
    assert tx.metadata["base_variable"] == "chip_enrolled"
    assert {"06", "39", "41"} <= _M_CHIP_STATE_FIPS
    assert len(_M_CHIP_STATE_FIPS) == 21
    assert "48" not in _M_CHIP_STATE_FIPS


def test_m_chip_rule_drops_a_chip_row_whatever_its_provenance() -> None:
    """The concept rule reads the compiled spec's role and state, so a direct
    CHIP row in the older helper's id format is dropped too, while the national
    row survives."""
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _cms_medicaid_enrollment_fact(
                "2024-12",
                value=1_700_000,
                measure_id="total_chip_enrollment",
                geography_level="state",
                geography_id="0400000US06",
                geography_slug="ca",
            ),
            _cms_medicaid_enrollment_fact(
                "2024-12",
                value=7_000_000,
                measure_id="total_chip_enrollment",
            ),
        ]
    )

    chip = [
        spec.name
        for spec in registry.specs
        if spec.metadata.get("target_role") == "chip_enrollment"
    ]
    assert chip == ["cms_medicaid.month2024_12.us.total_chip_enrollment"]


def test_direct_chip_enrollment_fact_maps_to_chip_enrolled() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _cms_medicaid_enrollment_fact(
                "2024-12",
                value=7_000_000,
                measure_id="total_chip_enrollment",
            ),
        ]
    )

    specs = {spec.name: spec for spec in registry.specs}
    spec = specs["cms_medicaid.month2024_12.us.total_chip_enrollment"]
    assert spec.family == "cms_medicaid"
    assert spec.value == 7_000_000
    assert spec.metadata["target_role"] == "chip_enrollment"
    assert spec.metadata["base_variable"] == "chip_enrolled"
    assert spec.metadata["measure_mode"] == "indicator_sum"
    assert "base_variables" not in spec.metadata


def test_direct_chip_enrollment_fact_prevents_duplicate_derived_chip_target() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _cms_medicaid_enrollment_fact(
                "2024-12",
                value=80_000_000,
                measure_id="total_medicaid_enrollment",
            ),
            _cms_medicaid_enrollment_fact(
                "2024-12",
                value=90_000_000,
            ),
            _cms_medicaid_enrollment_fact(
                "2024-12",
                value=7_000_000,
                measure_id="total_chip_enrollment",
            ),
        ]
    )

    chip_specs = [
        spec
        for spec in registry.specs
        if spec.name == "cms_medicaid.month2024_12.us.total_chip_enrollment"
    ]
    assert len(chip_specs) == 1
    assert chip_specs[0].value == 7_000_000
    assert chip_specs[0].metadata["target_role"] == "chip_enrollment"
    assert "derived_operation" not in chip_specs[0].metadata


def test_snap_household_caseload_fact_maps_to_snap_indicator() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _usda_snap_caseload_fact(
                measure_id="average_monthly_households",
                value=22_255_000,
            ),
        ]
    )

    specs = {spec.name: spec for spec in registry.specs}
    spec = specs[
        "usda_snap.fy2024.national_average_monthly_households.national_total"
        ".average_monthly_households"
    ]
    assert spec.family == "usda_snap"
    assert spec.value == 22_255_000
    assert spec.metadata["target_role"] == "snap_households"
    assert spec.metadata["base_variable"] == "snap"
    assert spec.metadata["measure_mode"] == "indicator_sum"
    assert "indicator_map_to" not in spec.metadata
    assert "state_fips" not in spec.metadata


def test_state_snap_household_caseload_fact_compiles_with_state_fips() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _usda_snap_caseload_fact(
                measure_id="average_monthly_households",
                value=1_507_000,
                record_set_slug="state_average_monthly_households.nero",
                value_id="ny",
                geography_level="state",
                geography_id="0400000US36",
            ),
        ]
    )

    specs = {spec.name: spec for spec in registry.specs}
    spec = specs[
        "usda_snap.fy2024.state_average_monthly_households.nero.ny"
        ".average_monthly_households"
    ]
    assert spec.family == "usda_snap"
    assert spec.value == 1_507_000
    assert spec.metadata["target_role"] == "snap_households"
    assert spec.metadata["base_variable"] == "snap"
    assert spec.metadata["measure_mode"] == "indicator_sum"
    assert "indicator_map_to" not in spec.metadata
    assert spec.metadata["state_fips"] == "36"


def test_snap_person_caseload_fact_counts_snap_unit_members() -> None:
    # microcosm#1843: FNS average monthly persons counts the people in SPM
    # units with positive snap who are not excluded from the SNAP unit, so
    # the persons target shares the household target's units. Like the
    # household target, it averages the year's months (microcosm#1713).
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _usda_snap_caseload_fact(
                measure_id="average_monthly_persons",
                value=41_690_000,
                record_set_slug="national_average_monthly_persons",
                entity_name="person",
            ),
        ]
    )

    specs = [spec for spec in registry.specs if "average_monthly_persons" in spec.name]
    assert len(specs) == 1
    spec = specs[0]
    assert spec.family == "usda_snap"
    assert spec.value == 41_690_000
    assert spec.metadata["target_role"] == "snap_persons"
    assert spec.metadata["base_variable"] == "is_snap_excluded_member"
    assert spec.metadata["measure_mode"] == "less_than_indicator_sum"
    assert spec.metadata["indicator_less_than"] == "1.0"
    assert spec.metadata["indicator_map_to"] == "person"
    assert spec.metadata["indicator_filter_variable"] == "snap"
    assert spec.metadata["indicator_months"] == "mean"
    assert "state_fips" not in spec.metadata


def test_state_snap_person_caseload_fact_compiles_with_state_fips() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _usda_snap_caseload_fact(
                measure_id="average_monthly_persons",
                value=2_890_000,
                record_set_slug="state_average_monthly_persons.nero",
                value_id="ny",
                geography_level="state",
                geography_id="0400000US36",
                entity_name="person",
            ),
            _usda_snap_caseload_fact(
                measure_id="average_monthly_households",
                value=1_507_000,
                record_set_slug="state_average_monthly_households.nero",
                value_id="ny",
                geography_level="state",
                geography_id="0400000US36",
            ),
        ]
    )

    specs = {spec.name: spec for spec in registry.specs}
    persons = specs[
        "usda_snap.fy2024.state_average_monthly_persons.nero.ny.average_monthly_persons"
    ]
    households = specs[
        "usda_snap.fy2024.state_average_monthly_households.nero.ny"
        ".average_monthly_households"
    ]
    assert persons.value == 2_890_000
    assert persons.metadata["target_role"] == "snap_persons"
    assert persons.metadata["state_fips"] == "36"
    # Both rows compile: distinct roles and measures keep them from
    # collapsing into one model target.
    assert households.metadata["target_role"] == "snap_households"
    assert households.metadata["state_fips"] == "36"


def test_ssa_ssi_recipients_national_fact_is_a_nonbinding_reference() -> None:
    # microcosm#508 owner adjudication (2026-07-23): the by-area national
    # all_areas_total (7,404,820) is the *federally administered* universe —
    # it includes ~115k state-supplement-only recipients with no federal SSI
    # payment — while engine ``ssi`` is the federal payment. It must never
    # bind: the national federal-payment caseload is the sum of the three
    # by-age band targets (7,289,843, role ssa_ssi_age_band_recipients).
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _ssa_ssi_by_area_fact(
                measure_id="recipient_count",
                value=7_404_820,
                record_set_concept="ssi_recipients.by_area_category",
                area_category="all_areas_total",
            ),
        ]
    )

    assert not [
        spec
        for spec in registry.specs
        if "ssi_recipients.by_area_category" in spec.name
    ]
    assert not [
        spec for spec in registry.specs if spec.value == pytest.approx(7_404_820)
    ]


def test_ssa_ssi_recipients_state_fact_compiles_with_state_fips() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _ssa_ssi_by_area_fact(
                measure_id="recipient_count",
                value=137_206,
                record_set_concept="ssi_recipients.by_area_category",
                area_category="alabama_total",
                geography_level="state",
                geography_id="0400000US01",
            ),
        ]
    )

    spec = {spec.name: spec for spec in registry.specs}[
        "ssa_supplement.cy2024.ssi_recipients.by_area_category"
        ".alabama_total.recipient_count"
    ]
    assert spec.family == "ssa"
    assert spec.metadata["target_role"] == "ssi_recipients"
    assert spec.metadata["measure_mode"] == "indicator_sum"
    assert spec.metadata["base_variable"] == "ssi"
    assert spec.metadata["state_fips"] == "01"


def test_ssa_ssi_recipient_eligibility_category_subrows_are_not_compiled() -> None:
    # PolicyEngine-US does not model the aged/blind/disabled SSI eligibility
    # split, so only the all-category "total" is a model counterpart; the
    # sub-rows are reviewed exclusions in the target-parity manifest.
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _ssa_ssi_by_area_fact(
                measure_id="recipient_count",
                value=1_161_623,
                record_set_concept="ssi_recipients.by_area_category",
                area_category="all_areas_aged",
            ),
        ]
    )

    assert not [spec for spec in registry.specs if "ssi_recipients" in spec.name]


def test_ssa_aged_category_row_can_never_bind_as_the_65_plus_age_band() -> None:
    """Role-separation guard (microcosm#508 adjudication, 2026-07-23).

    Table 7.B1's "aged" row (1,161,623) is the aged ELIGIBILITY CATEGORY —
    people who qualified under the age-65+ pathway — while the by-age 65+
    band (2,382,142) counts people aged 65+ across all categories, mostly
    disabled-category recipients who aged past 65. Feeding both through the
    compiler must leave exactly one binding 65+ target: the by-age band,
    under its distinct role, at the federal-payment value. Nobody gets to
    "fix" one number to the other.
    """

    aged_band_id = (
        "ssa_ssi_monthly.month2024_12.ssi_federal_payment_recipients."
        "by_age.age_65_or_older.recipient_count"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _ssa_ssi_by_area_fact(
                measure_id="recipient_count",
                value=1_161_623,
                record_set_concept="ssi_recipients.by_area_category",
                area_category="all_areas_aged",
            ),
            _dynamic_ledger_fact(
                source_record_id=aged_band_id,
                source_name="ssa",
                measure_id="recipient_count",
                value=2_382_142,
                period_value=2024,
                layout_record_set_id=(
                    "ssa_ssi_monthly.month2024_12.ssi_federal_payment_recipients.by_age"
                ),
                groupby_value_id="age_65_or_older",
                universe_constraints=[
                    {
                        "operator": ">=",
                        "role": "filter",
                        "unit": "years",
                        "value": 65,
                        "variable": "age",
                    },
                ],
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    aged_targets = [
        spec
        for spec in registry.specs
        if spec.metadata.get("target_role") == "ssa_ssi_age_band_recipients"
    ]
    assert [spec.name for spec in aged_targets] == [aged_band_id]
    assert aged_targets[0].value == 2_382_142
    # The category row compiled to nothing — under no role at all.
    assert not [
        spec for spec in registry.specs if spec.value == pytest.approx(1_161_623)
    ]


def test_ssa_ssi_by_age_row_with_unknown_groupby_fails_closed() -> None:
    # microcosm#508 role separation, second layer: a row wearing the by-age
    # layout but naming something outside the three-band vocabulary — say a
    # category label — must fail loudly, never quietly bind as a band.
    with pytest.raises(ValueError, match="unrecognized band groupby"):
        compile_us_fiscal_target_registry(
            [
                *packaged_reference_facts(),
                _ssa_ssi_by_age_fact(
                    groupby_value_id="all_areas_aged",
                    value=1_161_623,
                    universe_constraints=[
                        {
                            "operator": ">=",
                            "role": "filter",
                            "unit": "years",
                            "value": 65,
                            "variable": "age",
                        },
                    ],
                ),
            ],
            allow_unaged_dollar_targets=True,
        )


def test_ssa_ssi_by_age_row_with_noncanonical_operators_fails_closed() -> None:
    # sol round 2, finding 7: _age_bounds erases operator strictness and the
    # materializer applies lower <= age < upper — a row spelled "> 18" /
    # "<= 65" would silently bind a different stratum than its face value.
    with pytest.raises(ValueError, match="non-canonical age constraint"):
        compile_us_fiscal_target_registry(
            [
                *packaged_reference_facts(),
                _ssa_ssi_by_age_fact(
                    groupby_value_id="age_18_to_64",
                    value=3_905_779,
                    universe_constraints=[
                        {
                            "operator": ">",
                            "role": "filter",
                            "unit": "years",
                            "value": 18,
                            "variable": "age",
                        },
                        {
                            "operator": "<=",
                            "role": "filter",
                            "unit": "years",
                            "value": 65,
                            "variable": "age",
                        },
                    ],
                ),
            ],
            allow_unaged_dollar_targets=True,
        )


def test_ssa_ssi_by_age_row_with_mismatched_bounds_fails_closed() -> None:
    # A band id whose first-class age constraints disagree with it is a
    # corrupted upstream fact; refusing beats binding the wrong stratum.
    with pytest.raises(ValueError, match="disagrees with its age constraints"):
        compile_us_fiscal_target_registry(
            [
                *packaged_reference_facts(),
                _ssa_ssi_by_age_fact(
                    groupby_value_id="age_65_or_older",
                    value=2_382_142,
                    universe_constraints=[
                        {
                            "operator": ">=",
                            "role": "filter",
                            "unit": "years",
                            "value": 18,
                            "variable": "age",
                        },
                        {
                            "operator": "<",
                            "role": "filter",
                            "unit": "years",
                            "value": 65,
                            "variable": "age",
                        },
                    ],
                ),
            ],
            allow_unaged_dollar_targets=True,
        )


def test_ssa_ssi_state_payment_fact_compiles_as_dollar_sum() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _ssa_ssi_by_area_fact(
                measure_id="payment_amount",
                value=954_623_000,
                record_set_concept="ssi_payments.by_area_category",
                area_category="alabama_total",
                geography_level="state",
                geography_id="0400000US01",
            ),
        ]
    )

    spec = {spec.name: spec for spec in registry.specs}[
        "ssa_supplement.cy2024.ssi_payments.by_area_category"
        ".alabama_total.payment_amount"
    ]
    assert spec.family == "ssa"
    assert spec.metadata["target_role"] == "ssi_state_payments"
    assert spec.metadata["measure_mode"] == "sum"
    assert spec.metadata["base_variable"] == "ssi"
    assert spec.metadata["state_fips"] == "01"


def test_ssa_ssi_national_payment_by_area_is_not_double_counted() -> None:
    # The national by-area SSI payment equals the OASDI-table ssi_payments
    # figure already compiled as ssi_total; only the state rows are compiled.
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _ssa_ssi_by_area_fact(
                measure_id="payment_amount",
                value=63_079_493_000,
                record_set_concept="ssi_payments.by_area_category",
                area_category="all_areas_total",
            ),
        ]
    )

    assert not [
        spec for spec in registry.specs if "ssi_payments.by_area_category" in spec.name
    ]


def test_ssa_oasdi_ssi_payment_aggregates_still_compile() -> None:
    # Regression guard: the six national OASDI + SSI payment aggregates keep the
    # standing DIRECT_LEDGER_TARGETS mappings (family ssa) through the new SSA
    # dispatch, so the SSI recipient/payment extension never regresses them.
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _ssa_ssi_by_area_fact(
                measure_id="payment_amount",
                value=1_471_195_000_000,
                record_set_concept="oasdi_ssi_payments",
                area_category="social_security_benefits",
            ),
            _ssa_ssi_by_area_fact(
                measure_id="payment_amount",
                value=63_079_493_000,
                record_set_concept="oasdi_ssi_payments",
                area_category="ssi_payments",
            ),
        ]
    )

    specs = {spec.name: spec for spec in registry.specs}
    social_security = specs[
        "ssa_supplement.cy2024.oasdi_ssi_payments"
        ".social_security_benefits.payment_amount"
    ]
    assert social_security.metadata["target_role"] == "social_security_total"
    assert social_security.metadata["base_variable"] == "social_security"
    ssi_payments = specs[
        "ssa_supplement.cy2024.oasdi_ssi_payments.ssi_payments.payment_amount"
    ]
    assert ssi_payments.metadata["target_role"] == "ssi_total"
    assert ssi_payments.metadata["base_variable"] == "ssi"
    assert ssi_payments.metadata["measure_mode"] == "sum"


def test_bea_nipa_wages_map_to_employment_income_before_lsr() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _bea_national_fact(
                record_set_concept="total_wages_salaries",
                measure_id="wages_salaries_amount",
                groupby_value_id="a034rc",
                value=12_387_929_000_000,
            ),
        ]
    )

    spec = {spec.name: spec for spec in registry.specs}[
        "bea_nipa.cy2024.total_wages_salaries.a034rc.wages_salaries_amount"
    ]
    assert spec.family == "bea"
    assert spec.value == 12_387_929_000_000
    assert spec.metadata["base_variable"] == "employment_income_before_lsr"
    assert spec.metadata["target_role"] == "nipa_wages_and_salaries"
    assert spec.metadata["measure_mode"] == "sum"


def test_bea_nipa_proprietors_map_to_self_employment_expression() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _bea_national_fact(
                record_set_concept="proprietors_income",
                measure_id="amount",
                groupby_value_id="a041rc",
                value=2_023_080_000_000,
            ),
        ]
    )

    spec = {spec.name: spec for spec in registry.specs}[
        "bea_nipa.cy2024.proprietors_income.a041rc.amount"
    ]
    assert spec.family == "bea"
    assert spec.metadata["base_variables"] == (
        "self_employment_income_before_lsr,sstb_self_employment_income_before_lsr,"
        "farm_operations_income,partnership_s_corp_income"
    )
    assert spec.metadata["target_role"] == "nipa_proprietors_income"


def test_bea_other_nipa_series_are_not_compiled() -> None:
    # Only wages and proprietors are direct-sum NIPA targets (loss.py PR #994);
    # every other BEA series is a ledger reference fact, not a target.
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _bea_national_fact(
                record_set_concept="personal_income",
                measure_id="amount",
                groupby_value_id="a065rc",
                value=20_000_000_000_000,
            ),
        ]
    )

    assert not [spec for spec in registry.specs if "personal_income" in spec.name]


def test_bea_state_wages_are_deferred_not_compiled() -> None:
    # Raw place-of-work state wages need us-data's residence adjustment (PR #1034)
    # the feed cannot reproduce; the state distribution is deferred.
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=("bea_regional.cy2024.state_wages_salaries.al.amount"),
                source_name="bea",
                measure_id="amount",
                value=137_000_000_000,
                geography_level="state",
                geography_id="0400000US01",
                groupby_value_id="al",
                layout_record_set_id="bea_regional.cy2024.state_wages_salaries",
            ),
        ]
    )

    assert not [spec for spec in registry.specs if "state_wages_salaries" in spec.name]


def test_federal_reserve_net_worth_maps_to_net_worth_variable() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=(
                    "federal_reserve_z1.cy2024.households_nonprofits_balance_sheet"
                    ".net_worth.fl152090005.amount_outstanding"
                ),
                source_name="federal_reserve",
                measure_id="amount_outstanding",
                value=160_000_000_000_000,
                groupby_value_id="fl152090005",
                layout_record_set_id=(
                    "federal_reserve_z1.cy2024.households_nonprofits_balance_sheet"
                    ".net_worth"
                ),
            ),
        ]
    )

    spec = {spec.name: spec for spec in registry.specs}[
        "federal_reserve_z1.cy2024.households_nonprofits_balance_sheet"
        ".net_worth.fl152090005.amount_outstanding"
    ]
    assert spec.family == "federal_reserve"
    assert spec.value == 160_000_000_000_000
    assert spec.metadata["base_variable"] == "net_worth"
    assert spec.metadata["target_role"] == "household_net_worth"


def test_liheap_households_map_to_energy_subsidy_indicator() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=(
                    "hhs_acf_liheap.fy2024.national_profile.state_programs"
                    ".households_served"
                ),
                source_name="hhs_acf_liheap",
                measure_id="households_served",
                value=5_876_646,
                groupby_value_id="state_programs",
                layout_record_set_id="hhs_acf_liheap.fy2024.national_profile",
            ),
        ]
    )

    spec = {spec.name: spec for spec in registry.specs}[
        "hhs_acf_liheap.fy2024.national_profile.state_programs.households_served"
    ]
    assert spec.family == "hhs_acf_liheap"
    assert spec.value == 5_876_646
    assert spec.metadata["base_variable"] == "spm_unit_energy_subsidy"
    assert spec.metadata["target_role"] == "liheap_households"
    assert spec.metadata["measure_mode"] == "indicator_sum"


def test_dynamic_us_fiscal_targets_use_builder_target_period() -> None:
    source_record_id = "irs_soi.ty2023.table_3_3.us.all.income_tax_liability_amount"

    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_income_tax_fact(2023, value=2_100_000_000_000),
        ],
        target_period=2025,
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs}
    spec = specs[source_record_id]
    assert spec.period == 2025
    assert spec.metadata["source_period"] == "2023"
    assert spec.metadata["target_period"] == "2025"
    assert spec.metadata["target_role"] == "federal_income_tax_total"


def test_static_jct_targets_use_builder_target_period() -> None:
    registry = compile_us_fiscal_target_registry(
        packaged_reference_facts(),
        target_period=2025,
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs}
    spec = specs[REFERENCE_JCT_TAX_EXPENDITURE_TARGETS["salt_deduction"]]
    assert spec.period == 2025
    assert spec.metadata["target_period"] == "2025"
    assert spec.metadata["target_role"] == "jct_tax_expenditure"


def test_cbo_individual_income_tax_receipts_do_not_enter_calibration() -> None:
    source_record_id = "cbo.fy2024.revenues.individual_income_taxes.actual_amount"

    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _cbo_income_tax_fact(2024, value=2_426_067_000_000),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs}
    assert source_record_id not in specs


def test_cbo_actual_and_projected_income_tax_receipts_emit_no_hard_target() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _cbo_income_tax_fact(
                2024,
                value=2_426_067_000_000,
                measure_id="actual_amount",
            ),
            _cbo_income_tax_fact(
                2025,
                value=2_656_000_000_000,
                measure_id="projected_amount",
            ),
        ],
        target_period=2025,
        allow_unaged_dollar_targets=True,
    )

    income_tax_specs = [
        spec
        for spec in registry.specs
        if spec.metadata.get("target_role") == "federal_income_tax_total"
    ]
    assert income_tax_specs == []


def test_soi_income_tax_liability_supplies_federal_income_tax_target() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_income_tax_fact(2023, value=2_100_000_000_000),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs}
    spec = specs["irs_soi.ty2023.table_3_3.us.all.income_tax_liability_amount"]
    assert spec.family == "irs_soi"
    assert spec.measure == "irs_soi.ty2023.table_3_3.us.all.income_tax_liability_amount"
    assert spec.metadata["target_role"] == "federal_income_tax_total"
    # SOI's income tax after credits (Form 1040 line 22), not the engine's
    # income_tax: it reads tax before credits less the nonrefundable credits.
    assert spec.metadata["source_variable"] == "income_tax_after_nonrefundable_credits"
    assert spec.metadata["variable"] == "income_tax_after_nonrefundable_credits"
    assert spec.metadata["materializer"] == "irs_soi_slice"
    assert spec.metadata["measure_mode"] == "sum"
    assert "base_variable" not in spec.metadata
    assert spec.metadata["base_variables"] == (
        "income_tax_before_credits,income_tax_non_refundable_credits"
    )
    assert spec.hierarchy is not None
    assert spec.hierarchy.category.id == (
        "irs_soi.income_tax_after_nonrefundable_credits"
    )
    assert spec.hierarchy.category.label == "Income tax after nonrefundable credits"


def test_soi_income_tax_after_credits_binds_line_22_not_income_tax() -> None:
    """A06500 and N06500 bind tax before credits less nonrefundable credits.

    SOI's guides put "income tax after credits" at Form 1040 line 22 for
    TY2021-TY2023, before every refundable credit and without the Schedule 2
    Part II taxes. The engine's ``income_tax`` subtracts the refundable
    credits and adds the net investment income tax, so no SOI income tax
    column reads it, and a SOI row that bound it again would fail here.
    """

    concept = "income_tax_after_nonrefundable_credits"
    assert (
        fiscal_targets.SOI_AMOUNT_MEASURE_VARIABLES["income_tax_liability_amount"]
        == concept
    )
    assert (
        fiscal_targets.SOI_RETURN_MEASURE_VARIABLES["income_tax_liability_returns"]
        == concept
    )
    assert fiscal_targets.SOI_DIFFERENCE_CONCEPTS[concept] == (
        "income_tax_before_credits",
        "income_tax_non_refundable_credits",
    )
    assert concept not in fiscal_targets.SOI_VARIABLE_MAP
    assert fiscal_targets._soi_base_variables(concept) == (
        "income_tax_before_credits",
        "income_tax_non_refundable_credits",
    )
    bound = {
        variable
        for concept_name in (
            *fiscal_targets.SOI_AMOUNT_MEASURE_VARIABLES.values(),
            *fiscal_targets.SOI_RETURN_MEASURE_VARIABLES.values(),
        )
        if concept_name != "count"
        for variable in fiscal_targets._soi_base_variables(concept_name)
    }
    assert "income_tax" not in bound
    # The engine's float32 cap leaves a residue where credits exceed the tax
    # (the soi_difference_concepts register's note), so no row reads it.
    assert "income_tax_capped_non_refundable_credits" not in bound
    # Income tax before credits (A05800) keeps its own variable.
    assert fiscal_targets._soi_base_variables(
        fiscal_targets.SOI_AMOUNT_MEASURE_VARIABLES["income_tax_before_credits_amount"]
    ) == ("income_tax_before_credits",)


def test_soi_amount_and_return_rows_of_one_column_share_a_concept() -> None:
    """``X_amount`` and ``X_returns`` (or ``X_claims``, ``X_count``) bind one
    concept, so a returns row counts the units whose amount it sums."""

    amounts = {
        measure.removesuffix("_amount"): concept
        for measure, concept in fiscal_targets.SOI_AMOUNT_MEASURE_VARIABLES.items()
        if measure.endswith("_amount")
    }
    pairs = {}
    for measure, concept in fiscal_targets.SOI_RETURN_MEASURE_VARIABLES.items():
        stem = next(
            measure.removesuffix(suffix)
            for suffix in ("_returns", "_claims", "_count")
            if measure.endswith(suffix)
        )
        if stem in amounts:
            pairs[measure] = (amounts[stem], concept)
    assert len(pairs) >= 41
    assert {
        measure: concepts
        for measure, concepts in pairs.items()
        if concepts[0] != concepts[1]
    } == {}


def test_every_reachable_soi_concept_resolves_in_exactly_one_register() -> None:
    """A concept is one engine variable (``SOI_VARIABLE_MAP``) or one engine
    variable less another (``SOI_DIFFERENCE_CONCEPTS``), never both."""

    reachable = {
        *fiscal_targets.SOI_AMOUNT_MEASURE_VARIABLES.values(),
        *fiscal_targets.SOI_RETURN_MEASURE_VARIABLES.values(),
        # _soi_layout_variable_override's concepts.
        "eitc",
        "tip_income",
    } - {"count"}
    single = set(fiscal_targets.SOI_VARIABLE_MAP)
    difference = set(fiscal_targets.SOI_DIFFERENCE_CONCEPTS)
    assert not single & difference
    assert {
        concept
        for concept in reachable
        if (concept in single) + (concept in difference) != 1
    } == set()
    for concept in difference:
        assert len(fiscal_targets._soi_base_variables(concept)) == 2


@pytest.mark.parametrize(
    ("minuend", "subtrahend", "value"),
    [
        (5_000.0, 2_000.0, 3_000.0),
        # A head of household's float32 engine values: credits exceed tax.
        (14.039843559265137, 1_082.97998046875, 0.0),
        (1_000.0, 1_000.0, 0.0),
        (0.0, 0.0, 0.0),
        # Form 1040 rounding: drop amounts under 50 cents, raise 50 to 99.
        (1_000.49, 1_000.0, 0.0),
        (1_000.5, 1_000.0, 1.0),
        (3_000.4, 0.0, 3_000.0),
        (9_999_999.75, 0.0, 10_000_000.0),
    ],
)
def test_soi_difference_concept_values_floor_at_zero_in_whole_dollars(
    minuend, subtrahend, value
) -> None:
    assert fiscal_targets.soi_difference_concept_values(
        np.asarray([minuend]), np.asarray([subtrahend])
    ).tolist() == [value]


@pytest.mark.parametrize(
    ("shape_a", "shape_b"), [((3,), (2,)), ((2, 1), (2,)), ((0,), (1,))]
)
def test_soi_difference_concept_values_refuses_misaligned_units(
    shape_a, shape_b
) -> None:
    with pytest.raises(ValueError, match="per tax unit"):
        fiscal_targets.soi_difference_concept_values(
            np.zeros(shape_a), np.zeros(shape_b)
        )


def test_state_income_tax_target_exposes_policyengine_variable() -> None:
    source_record_id = (
        "census_stc.fy2023.individual_income_tax_collections.ca.t40.collections"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=source_record_id,
                source_name="census_stc",
                measure_id="collections",
                value=150_000_000_000,
                period_value=2023,
                geography_level="state",
                geography_id="0400000US06",
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    spec = specs[source_record_id]
    assert spec.family == "state_income_tax"
    assert spec.metadata["materializer"] == "policyengine_variable"
    assert spec.metadata["measure_mode"] == "sum"
    assert spec.metadata["base_variable"] == "state_income_tax"
    assert spec.metadata["state_fips"] == "06"


def test_dynamic_us_fiscal_targets_choose_latest_available_source_period() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_income_tax_fact(2022, value=2_000_000_000_000),
            _soi_income_tax_fact(2023, value=2_100_000_000_000),
        ],
        allow_unaged_dollar_targets=True,
    )

    by_source_record_id = {
        spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs
    }
    assert "irs_soi.ty2022.table_3_3.us.all.income_tax_liability_amount" not in (
        by_source_record_id
    )
    spec = by_source_record_id[
        "irs_soi.ty2023.table_3_3.us.all.income_tax_liability_amount"
    ]
    assert spec.value == 2_100_000_000_000
    assert spec.metadata["source_period"] == "2023"
    assert spec.metadata["target_period"] == "2024"


def test_dynamic_us_fiscal_targets_do_not_prefer_future_observed_years() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_income_tax_fact(2023, value=2_100_000_000_000),
            _soi_income_tax_fact(2025, value=2_600_000_000_000),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    by_source_record_id = {
        spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs
    }
    assert "irs_soi.ty2025.table_3_3.us.all.income_tax_liability_amount" not in (
        by_source_record_id
    )
    spec = by_source_record_id[
        "irs_soi.ty2023.table_3_3.us.all.income_tax_liability_amount"
    ]
    assert spec.value == 2_100_000_000_000
    assert spec.period == 2024


def test_dynamic_us_fiscal_targets_skip_future_only_source_periods() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_income_tax_fact(2025, value=2_600_000_000_000),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    by_source_record_id = {
        spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs
    }
    assert "irs_soi.ty2025.table_3_3.us.all.income_tax_liability_amount" not in (
        by_source_record_id
    )


def test_dynamic_us_fiscal_targets_do_not_prefer_future_month_periods() -> None:
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _cms_medicaid_enrollment_fact(
                "2024-12",
                value=80_000_000,
            ),
            _cms_medicaid_enrollment_fact(
                "2025-12",
                value=82_000_000,
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    by_source_record_id = {
        spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs
    }
    assert (
        "cms_medicaid.month2025_12.us.total_medicaid_chip_enrollment"
        not in by_source_record_id
    )
    spec = by_source_record_id[
        "cms_medicaid.month2024_12.us.total_medicaid_chip_enrollment"
    ]
    assert spec.value == 80_000_000
    assert spec.metadata["source_period"] == "2024-12"
    assert spec.period == 2024


def test_dynamic_us_fiscal_targets_skip_zero_cms_month_when_prior_positive_exists() -> (
    None
):
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _cms_medicaid_enrollment_fact(
                "2024-11",
                value=306_161,
                geography_level="state",
                geography_id="0400000US44",
                geography_slug="ri",
            ),
            _cms_medicaid_enrollment_fact(
                "2024-12",
                value=0,
                geography_level="state",
                geography_id="0400000US44",
                geography_slug="ri",
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    by_source_record_id = {
        spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs
    }
    assert (
        "cms_medicaid.month2024_12.ri.total_medicaid_chip_enrollment"
        not in by_source_record_id
    )
    spec = by_source_record_id[
        "cms_medicaid.month2024_11.ri.total_medicaid_chip_enrollment"
    ]
    assert spec.value == 306_161
    assert spec.metadata["source_period"] == "2024-11"
    assert spec.metadata["state_fips"] == "44"


def test_dynamic_us_fiscal_targets_drop_zero_cms_month_when_only_future_positive_exists() -> (
    None
):
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _cms_medicaid_enrollment_fact(
                "2024-12",
                value=0,
                geography_level="state",
                geography_id="0400000US44",
                geography_slug="ri",
            ),
            _cms_medicaid_enrollment_fact(
                "2025-12",
                value=301_340,
                geography_level="state",
                geography_id="0400000US44",
                geography_slug="ri",
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    source_record_ids = {
        spec.metadata["ledger_source_record_id"] for spec in registry.specs
    }
    assert (
        "cms_medicaid.month2024_12.ri.total_medicaid_chip_enrollment"
        not in source_record_ids
    )
    assert (
        "cms_medicaid.month2025_12.ri.total_medicaid_chip_enrollment"
        not in source_record_ids
    )


def test_cms_aca_references_use_current_annual_aca_variables() -> None:
    marketplace_source_record_id = (
        "cms_aca.oep2024.state_marketplace.ca.marketplace_enrollment"
    )
    aptc_source_record_id = "cms_aca.oep2024.state_marketplace.ca.aptc_recipients"
    bronze_source_record_id = "cms_aca.oep2024.state_metal.ca.bronze_aptc_consumers"
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=marketplace_source_record_id,
                source_name="cms_aca",
                measure_id="marketplace_enrollment",
                value=1_784_653,
                geography_level="state",
                geography_id="0400000US06",
                groupby_value_id="ca",
            ),
            _cms_aptc_recipients_fact(
                st="ca",
                fips="06",
                value=1_568_732,
                period_value=2024,
            ),
            _dynamic_ledger_fact(
                source_record_id=bronze_source_record_id,
                source_name="cms_aca",
                measure_id="bronze_aptc_consumers",
                value=1_000_000,
                geography_level="state",
                geography_id="0400000US06",
                groupby_value_id="ca",
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    marketplace = specs[marketplace_source_record_id]
    assert marketplace.family == "cms_aca"
    assert marketplace.metadata["target_role"] == "aca_enrollment"
    assert marketplace.metadata["measure_mode"] == "indicator_sum"
    assert (
        marketplace.metadata["base_variable"]
        == "has_marketplace_health_coverage_at_interview"
    )
    assert marketplace.metadata["state_fips"] == "06"

    aptc = specs[aptc_source_record_id]
    assert aptc.family == "cms_aca"
    assert aptc.metadata["target_role"] == "aca_ptc_recipients"
    assert aptc.metadata["measure_mode"] == "indicator_sum"
    assert aptc.metadata["base_variable"] == "assigned_aca_ptc"
    assert aptc.metadata["indicator_map_to"] == "person"
    assert aptc.metadata["indicator_filter_variable"] == "is_aca_ptc_eligible"
    assert aptc.metadata["state_fips"] == "06"

    bronze = specs[bronze_source_record_id]
    assert bronze.family == "cms_aca"
    assert bronze.metadata["target_role"] == "aca_bronze_aptc_consumers"
    assert bronze.metadata["measure_mode"] == "less_than_indicator_sum"
    assert (
        bronze.metadata["base_variable"] == "selected_marketplace_plan_benchmark_ratio"
    )
    assert bronze.metadata["indicator_less_than"] == "1.0"
    assert bronze.metadata["indicator_filter_variable"] == "assigned_aca_ptc"
    assert bronze.metadata["state_fips"] == "06"


def test_soi_premium_tax_credit_targets_use_annual_assigned_ptc() -> None:
    amount_source_record_id = (
        "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount"
    )
    returns_source_record_id = (
        "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns"
    )
    state_amount_source_record_id = (
        "irs_soi.ty2022.historic_table_2.state_broad.ca.all.premium_tax_credit_amount"
    )
    state_returns_source_record_id = (
        "irs_soi.ty2022.historic_table_2.state_broad.ca.all.premium_tax_credit_returns"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=amount_source_record_id,
                source_name="irs_soi",
                measure_id="premium_tax_credit_amount",
                value=53_910_175_000,
                period_value=2022,
                dimensions={"income_range": "all", "filing_status": "all"},
            ),
            _dynamic_ledger_fact(
                source_record_id=returns_source_record_id,
                source_name="irs_soi",
                measure_id="premium_tax_credit_returns",
                value=12_000_000,
                period_value=2022,
                dimensions={"income_range": "all", "filing_status": "all"},
            ),
            _dynamic_ledger_fact(
                source_record_id=state_amount_source_record_id,
                source_name="irs_soi",
                measure_id="premium_tax_credit_amount",
                value=6_000_000_000,
                period_value=2022,
                geography_level="state",
                geography_id="0400000US06",
                dimensions={"income_range": "all", "filing_status": "all"},
            ),
            _dynamic_ledger_fact(
                source_record_id=state_returns_source_record_id,
                source_name="irs_soi",
                measure_id="premium_tax_credit_returns",
                value=1_000_000,
                period_value=2022,
                geography_level="state",
                geography_id="0400000US06",
                dimensions={"income_range": "all", "filing_status": "all"},
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    amount = specs[amount_source_record_id]
    assert amount.family == "irs_soi"
    assert amount.metadata["target_role"] == "aca_spending"
    assert amount.metadata["variable"] == "assigned_aca_ptc"
    assert amount.metadata["materializer"] == "irs_soi_slice"
    assert amount.metadata["measure_mode"] == "sum"
    assert amount.metadata["base_variable"] == "assigned_aca_ptc"
    assert "count" not in amount.metadata

    returns = specs[returns_source_record_id]
    assert returns.family == "irs_soi"
    assert returns.metadata["target_role"] == "aca_ptc_returns"
    assert returns.metadata["variable"] == "assigned_aca_ptc"
    assert returns.metadata["materializer"] == "irs_soi_slice"
    assert returns.metadata["measure_mode"] == "indicator_sum"

    state_amount = specs[state_amount_source_record_id]
    assert state_amount.metadata["target_role"] == "aca_spending"
    assert state_amount.metadata["state_fips"] == "06"

    state_returns = specs[state_returns_source_record_id]
    assert state_returns.metadata["target_role"] == "aca_ptc_returns"
    assert state_returns.metadata["state_fips"] == "06"
    assert returns.metadata["base_variable"] == "assigned_aca_ptc"
    assert "count" not in returns.metadata


def _cms_country_aptc_recipients_fact(
    *,
    value: object,
    period_value: int | str = 2024,
    period_type: str = "calendar_year",
    record_set_id: str = "cms_aca.oep2024.state_marketplace",
    unit: str = "count",
    geography_id: str = "0100000US",
    groupby_dimension: str = "",
    groupby_value_id: str = "us",
    dimensions: dict[str, object] | None = None,
) -> dict[str, object]:
    fact = _dynamic_ledger_fact(
        source_record_id=f"{record_set_id}.us.aptc_recipients",
        source_name="cms_aca",
        measure_id="aptc_recipients",
        value=0.0,
        period_value=period_value,
        geography_level="country",
        geography_id=geography_id,
        groupby_dimension=groupby_dimension,
        groupby_value_id=groupby_value_id,
        layout_record_set_id=record_set_id,
        dimensions=dimensions,
    )
    fact["value"] = value
    fact["period"] = {"type": period_type, "value": period_value}
    fact["observed_measure"]["unit"] = unit
    return fact


def test_cms_aca_derives_state_outlays_national_rollups_and_drops_stale_soi_ptc() -> (
    None
):
    """Decision d3800: CMS OEP 2024 state APTC recipients * average monthly APTC * 12
    produces 51 state outlays plus national outlays & recipient rollups sharing
    the state hierarchy category, and drops older TY2022 IRS SOI PTC rows, which
    the same facts without the CMS rows keep. The drop has no switch since
    microcosm#1994."""
    from microcosm.build.us_runtime.fiscal_targets import US_STATE_FIPS_TO_POSTAL

    facts = list(packaged_reference_facts())
    expected_us_recipients = 0.0
    expected_us_outlays = 0.0
    for idx, (fips, postal) in enumerate(sorted(US_STATE_FIPS_TO_POSTAL.items()), 1):
        st = postal.lower()
        recipients = float(idx * 10_000)
        avg_monthly = float(400 + idx)
        expected_us_recipients += recipients
        expected_us_outlays += recipients * avg_monthly * 12.0
        facts.append(
            _cms_aptc_recipients_fact(
                st=st,
                fips=fips,
                value=recipients,
                period_value=2024,
            )
        )
        facts.append(
            _cms_avg_monthly_fact(
                st=st, fips=fips, value=avg_monthly, period_value=2024
            )
        )

    stale_ids = (
        "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount",
        "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns",
        "irs_soi.ty2022.historic_table_2.state_broad.ca.all.premium_tax_credit_amount",
        "irs_soi.ty2022.historic_table_2.state_broad.ca.all.premium_tax_credit_returns",
    )
    facts.extend(
        [
            _dynamic_ledger_fact(
                source_record_id=stale_ids[0],
                source_name="irs_soi",
                measure_id="premium_tax_credit_amount",
                value=53_910_175_000,
                period_value=2022,
                dimensions={"income_range": "all", "filing_status": "all"},
            ),
            _dynamic_ledger_fact(
                source_record_id=stale_ids[1],
                source_name="irs_soi",
                measure_id="premium_tax_credit_returns",
                value=7_841_370,
                period_value=2022,
                dimensions={"income_range": "all", "filing_status": "all"},
            ),
            _dynamic_ledger_fact(
                source_record_id=stale_ids[2],
                source_name="irs_soi",
                measure_id="premium_tax_credit_amount",
                value=6_000_000_000,
                period_value=2022,
                geography_level="state",
                geography_id="0400000US06",
                dimensions={"income_range": "all", "filing_status": "all"},
            ),
            _dynamic_ledger_fact(
                source_record_id=stale_ids[3],
                source_name="irs_soi",
                measure_id="premium_tax_credit_returns",
                value=1_000_000,
                period_value=2022,
                geography_level="state",
                geography_id="0400000US06",
                dimensions={"income_range": "all", "filing_status": "all"},
            ),
        ]
    )

    registry = compile_us_fiscal_target_registry(
        facts,
        target_period=2024,
        age_targets=True,
        allow_unaged_dollar_targets=True,
    )
    specs = {spec.name: spec for spec in registry.specs}

    for stale_id in stale_ids:
        assert stale_id not in specs

    ca_recips = specs["cms_aca.oep2024.state_marketplace.ca.aptc_recipients"]
    ca_outlays = specs["cms_aca.oep2024.state_marketplace.ca.annualized_aptc_outlays"]
    assert ca_outlays.family == "cms_aca"
    assert ca_outlays.metadata["target_role"] == "aca_spending"
    assert ca_outlays.metadata["base_variable"] == "assigned_aca_ptc"
    assert ca_outlays.metadata["measure_mode"] == "sum"
    assert ca_outlays.metadata["state_fips"] == "06"
    assert ca_outlays.metadata["ledger_geography_level"] == "state"
    assert ca_outlays.metadata["ledger_geography_id"] == "0400000US06"

    us_outlays = specs["cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays"]
    assert us_outlays.value == pytest.approx(expected_us_outlays, rel=1e-12)
    assert us_outlays.metadata["target_role"] == "aca_spending"
    assert us_outlays.metadata["ledger_geography_level"] == "country"
    assert us_outlays.metadata["ledger_geography_id"] == "0100000US"
    assert us_outlays.metadata["base_variable"] == "assigned_aca_ptc"
    assert us_outlays.hierarchy.category == ca_outlays.hierarchy.category

    us_recips = specs["cms_aca.oep2024.state_marketplace.us.aptc_recipients"]
    assert us_recips.value == pytest.approx(expected_us_recipients, rel=1e-12)
    assert us_recips.metadata["target_role"] == "aca_ptc_recipients"
    assert us_recips.metadata["measure_mode"] == "indicator_sum"
    assert us_recips.metadata["indicator_map_to"] == "person"
    assert us_recips.metadata["indicator_filter_variable"] == "is_aca_ptc_eligible"
    assert us_recips.metadata["ledger_geography_level"] == "country"
    assert us_recips.metadata["ledger_geography_id"] == "0100000US"
    # P3-1: national and state APTC recipients share the same hierarchy category.
    assert us_recips.hierarchy.category == ca_recips.hierarchy.category
    assert us_recips.hierarchy.geography.level == "country"
    assert ca_recips.hierarchy.geography.level == "state"

    # R3 P3-3 & R4 P3-1: calendar_year_2024 period spelling on target_period OR
    # on CMS source facts emits identical national CMS rollups and supersedes
    # stale TY2022 SOI PTC identically to integer 2024.
    spelled_registry = compile_us_fiscal_target_registry(
        facts,
        target_period="calendar_year_2024",
        age_targets=True,
    )
    spelled_specs = {spec.name: spec for spec in spelled_registry.specs}
    assert (
        "cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays" in spelled_specs
    )
    assert "cms_aca.oep2024.state_marketplace.us.aptc_recipients" in spelled_specs
    for stale_id in stale_ids:
        assert stale_id not in spelled_specs

    import copy

    spelled_source_facts = []
    for fact in facts:
        copied = copy.deepcopy(fact)
        if (
            copied.get("source", {}).get("source_name") == "cms_aca"
            or copied.get("observed_measure", {}).get("source_name") == "cms_aca"
        ):
            copied["period"] = {"type": "calendar_year", "value": "calendar_year_2024"}
        spelled_source_facts.append(copied)
    spelled_source_reg = compile_us_fiscal_target_registry(
        spelled_source_facts,
        target_period=2024,
        age_targets=True,
    )
    spelled_source_specs = {spec.name: spec for spec in spelled_source_reg.specs}
    assert (
        "cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays"
        in spelled_source_specs
    )
    assert (
        "cms_aca.oep2024.state_marketplace.us.aptc_recipients" in spelled_source_specs
    )
    for stale_id in stale_ids:
        assert stale_id not in spelled_source_specs

    # P1-3: without the CMS rows the SOI PTC controls stay intact, so the
    # stale ids above are real rows that the CMS rows supersede. ACS local
    # turned the supersession off until microcosm#1720; microcosm#1994 removed
    # the switch.
    without_cms = [
        fact
        for fact in facts
        if fact.get("source", {}).get("source_name") != "cms_aca"
        and fact.get("observed_measure", {}).get("source_name") != "cms_aca"
    ]
    assert len(without_cms) == len(facts) - 2 * len(US_STATE_FIPS_TO_POSTAL)
    soi_registry = compile_us_fiscal_target_registry(
        without_cms,
        target_period=2024,
        age_targets=True,
        allow_unaged_dollar_targets=True,
    )
    soi_specs = {spec.name: spec for spec in soi_registry.specs}
    for stale_id in stale_ids:
        assert stale_id in soi_specs
    assert not [spec for spec in soi_registry.specs if spec.family == "cms_aca"]


def test_cms_aca_partial_feed_keeps_national_and_uncovered_state_soi_controls() -> None:
    """P1-2 regression: a CA-only 2024 CMS feed replaces ONLY CA's stale state
    SOI PTC rows while preserving NY's state SOI PTC rows and national SOI PTC."""
    facts = [
        *packaged_reference_facts(),
        _cms_aptc_recipients_fact(
            st="ca", fips="06", value=1_500_000, period_value=2024
        ),
        _cms_avg_monthly_fact(st="ca", fips="06", value=500.0, period_value=2024),
        _dynamic_ledger_fact(
            source_record_id="irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount",
            source_name="irs_soi",
            measure_id="premium_tax_credit_amount",
            value=53_910_175_000,
            period_value=2022,
            dimensions={"income_range": "all", "filing_status": "all"},
        ),
        _dynamic_ledger_fact(
            source_record_id="irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns",
            source_name="irs_soi",
            measure_id="premium_tax_credit_returns",
            value=7_841_370,
            period_value=2022,
            dimensions={"income_range": "all", "filing_status": "all"},
        ),
        _dynamic_ledger_fact(
            source_record_id="irs_soi.ty2022.historic_table_2.state_broad.ca.all.premium_tax_credit_amount",
            source_name="irs_soi",
            measure_id="premium_tax_credit_amount",
            value=6_000_000_000,
            period_value=2022,
            geography_level="state",
            geography_id="0400000US06",
            dimensions={"income_range": "all", "filing_status": "all"},
        ),
        _dynamic_ledger_fact(
            source_record_id="irs_soi.ty2022.historic_table_2.state_broad.ny.all.premium_tax_credit_amount",
            source_name="irs_soi",
            measure_id="premium_tax_credit_amount",
            value=2_000_000_000,
            period_value=2022,
            geography_level="state",
            geography_id="0400000US36",
            dimensions={"income_range": "all", "filing_status": "all"},
        ),
    ]
    registry = compile_us_fiscal_target_registry(
        facts,
        target_period=2024,
        age_targets=True,
        allow_unaged_dollar_targets=True,
    )
    specs = {spec.name: spec for spec in registry.specs}
    assert (
        specs["cms_aca.oep2024.state_marketplace.ca.annualized_aptc_outlays"].value
        == 9_000_000_000.0
    )
    assert "cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays" not in specs
    assert "cms_aca.oep2024.state_marketplace.us.aptc_recipients" not in specs
    # CA state SOI PTC dropped; NY state SOI PTC and national SOI PTC preserved!
    assert (
        "irs_soi.ty2022.historic_table_2.state_broad.ca.all.premium_tax_credit_amount"
        not in specs
    )
    assert (
        "irs_soi.ty2022.historic_table_2.state_broad.ny.all.premium_tax_credit_amount"
        in specs
    )
    assert "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount" in specs
    assert "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns" in specs


def test_cms_aca_mixed_vintage_and_duplicate_record_set_selects_complete_cohort() -> (
    None
):
    """R3 P1 / P2-1 / P2-2 regressions:
    1. Mixed-vintage 51-state OEP 2023 + CA-only OEP 2024 on a 2024 build
       selects the latest (2024) cohort so undeclared ``cms_aca.oep2023`` never
       leaks into release target parity, while preserving national TY2022 SOI
       critical targets.
    2. Competing complete 51-state 2024 cohorts prefer canonical
       ``cms_aca.oep2024.state_marketplace`` over ``cms_aca.oep2024.zz_alt``,
       and a standalone non-canonical 51-state cohort never drops national
       TY2022 SOI critical targets.
    3. Within the same period, 50 paired states outrank 51 unpaired recipients."""
    from microcosm.build.us_runtime.fiscal_targets import US_STATE_FIPS_TO_POSTAL

    sorted_states = sorted(US_STATE_FIPS_TO_POSTAL.items())
    national_soi = [
        _dynamic_ledger_fact(
            source_record_id="irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount",
            source_name="irs_soi",
            measure_id="premium_tax_credit_amount",
            value=53_910_175_000,
            period_value=2022,
            dimensions={"income_range": "all", "filing_status": "all"},
        ),
        _dynamic_ledger_fact(
            source_record_id="irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns",
            source_name="irs_soi",
            measure_id="premium_tax_credit_returns",
            value=7_841_370,
            period_value=2022,
            dimensions={"income_range": "all", "filing_status": "all"},
        ),
    ]

    # Case 1 (R3 P1): 51-state 2023 + CA-only 2024 selects 2024 (never leaking
    # undeclared cms_aca.oep2023) and preserves national TY2022 SOI critical rows.
    mixed_facts = [*packaged_reference_facts(), *national_soi]
    for idx, (fips, postal) in enumerate(sorted_states, 1):
        st = postal.lower()
        mixed_facts.append(
            _cms_aptc_recipients_fact(
                st=st,
                fips=fips,
                value=float(idx * 1_000),
                period_value=2023,
                record_set_id="cms_aca.oep2023.state_marketplace",
            )
        )
        mixed_facts.append(
            _cms_avg_monthly_fact(
                st=st,
                fips=fips,
                value=450.0,
                period_value=2023,
                record_set_id="cms_aca.oep2023.state_marketplace",
            )
        )
    # Include a 2023 Bronze row for an uncovered state (NY) to verify R4 P1:
    # mixed-vintage filtering applies across ALL cms_aca rows (not only APTC
    # recipients), so undeclared cms_aca.oep2023 Bronze rows never leak into
    # release target parity.
    mixed_facts.append(
        _dynamic_ledger_fact(
            source_record_id="cms_aca.oep2023.state_metal.ny.bronze_aptc_consumers",
            source_name="cms_aca",
            measure_id="bronze_aptc_consumers",
            value=100_000.0,
            period_value=2023,
            geography_level="state",
            geography_id="0400000US36",
            groupby_value_id="ny",
            layout_record_set_id="cms_aca.oep2023.state_metal",
        )
    )
    mixed_facts.extend(
        [
            _cms_aptc_recipients_fact(
                st="ca",
                fips="06",
                value=1_500_000.0,
                period_value=2024,
                record_set_id="cms_aca.oep2024.state_marketplace",
            ),
            _cms_avg_monthly_fact(
                st="ca",
                fips="06",
                value=600.0,
                period_value=2024,
                record_set_id="cms_aca.oep2024.state_marketplace",
            ),
        ]
    )
    mixed_reg = compile_us_fiscal_target_registry(
        mixed_facts, target_period=2024, allow_unaged_dollar_targets=True
    )
    mixed_specs = {spec.name: spec for spec in mixed_reg.specs}
    assert not any(spec.name.startswith("cms_aca.oep2023.") for spec in mixed_reg.specs)
    assert "cms_aca.oep2024.state_marketplace.ca.aptc_recipients" in mixed_specs
    assert "cms_aca.oep2024.state_marketplace.ca.annualized_aptc_outlays" in mixed_specs
    assert (
        "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount"
        in mixed_specs
    )
    assert (
        "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns"
        in mixed_specs
    )

    # Case 2 (R3 P2-1): competing complete 2024 cohorts pick canonical
    # cms_aca.oep2024.state_marketplace over lexically higher zz_alt.
    competing_facts = [*packaged_reference_facts(), *national_soi]
    for idx, (fips, postal) in enumerate(sorted_states, 1):
        st = postal.lower()
        for rs, avg in (
            ("cms_aca.oep2024.state_marketplace", 500.0),
            ("cms_aca.oep2024.zz_alt", 700.0),
        ):
            competing_facts.append(
                _cms_aptc_recipients_fact(
                    st=st,
                    fips=fips,
                    value=float(idx * 1_000),
                    period_value=2024,
                    record_set_id=rs,
                )
            )
            competing_facts.append(
                _cms_avg_monthly_fact(
                    st=st,
                    fips=fips,
                    value=avg,
                    period_value=2024,
                    record_set_id=rs,
                )
            )
    competing_reg = compile_us_fiscal_target_registry(
        competing_facts, target_period=2024, age_targets=True
    )
    competing_specs = {spec.name: spec for spec in competing_reg.specs}
    assert (
        "cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays"
        in competing_specs
    )
    assert "cms_aca.oep2024.state_marketplace.us.aptc_recipients" in competing_specs
    assert not any(
        spec.name.startswith("cms_aca.oep2024.zz_alt.") for spec in competing_reg.specs
    )
    assert (
        "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount"
        not in competing_specs
    )

    # Standalone non-canonical 51-state cohort must NOT drop national SOI
    # critical targets because us_critical_targets.py only recognizes canonical
    # state_marketplace or TY2022 SOI names.
    alt_only_facts = [*packaged_reference_facts(), *national_soi]
    for idx, (fips, postal) in enumerate(sorted_states, 1):
        st = postal.lower()
        alt_only_facts.append(
            _cms_aptc_recipients_fact(
                st=st,
                fips=fips,
                value=float(idx * 1_000),
                period_value=2024,
                record_set_id="cms_aca.oep2024.zz_alt",
            )
        )
        alt_only_facts.append(
            _cms_avg_monthly_fact(
                st=st,
                fips=fips,
                value=500.0,
                period_value=2024,
                record_set_id="cms_aca.oep2024.zz_alt",
            )
        )
    alt_only_reg = compile_us_fiscal_target_registry(
        alt_only_facts, target_period=2024, allow_unaged_dollar_targets=True
    )
    alt_only_specs = {spec.name: spec for spec in alt_only_reg.specs}
    # R4 P2-1: standalone non-canonical cohort keeps national SOI critical
    # targets AND does NOT emit a conflicting non-canonical national CMS rollup.
    assert "cms_aca.oep2024.zz_alt.us.annualized_aptc_outlays" not in alt_only_specs
    assert "cms_aca.oep2024.zz_alt.us.aptc_recipients" not in alt_only_specs
    assert (
        "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount"
        in alt_only_specs
    )
    assert (
        "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns"
        in alt_only_specs
    )

    # Case 3 (R2 P2-2): 50 paired states outrank 51 unpaired recipient rows.
    pair_facts = list(packaged_reference_facts())
    for idx, (fips, postal) in enumerate(sorted_states, 1):
        st = postal.lower()
        pair_facts.append(
            _cms_aptc_recipients_fact(
                st=st,
                fips=fips,
                value=float(idx * 1_000),
                period_value=2024,
                record_set_id="cms_aca.oep2024.unpaired",
            )
        )
    for idx, (fips, postal) in enumerate(sorted_states[:50], 1):
        st = postal.lower()
        pair_facts.append(
            _cms_aptc_recipients_fact(
                st=st,
                fips=fips,
                value=float(idx * 1_000),
                period_value=2024,
                record_set_id="cms_aca.oep2024.paired50",
            )
        )
        pair_facts.append(
            _cms_avg_monthly_fact(
                st=st,
                fips=fips,
                value=500.0,
                period_value=2024,
                record_set_id="cms_aca.oep2024.paired50",
            )
        )
    pair_reg = compile_us_fiscal_target_registry(
        pair_facts, target_period=2024, age_targets=True
    )
    pair_outlays = [
        s
        for s in pair_reg.specs
        if s.family == "cms_aca" and s.metadata.get("target_role") == "aca_spending"
    ]
    assert len(pair_outlays) == 50


def test_cms_aca_strict_average_monthly_aptc_validation() -> None:
    """P2-3 regression: null average_monthly_aptc is treated as an incomplete
    pair (never coerced to $0), malformed/NaN/negative/boolean/non-USD/non-mean
    facts raise ValueError, and genuine 0.0 succeeds."""
    base_ca_recips = _cms_aptc_recipients_fact(
        st="ca", fips="06", value=1_500_000, period_value=2024
    )

    # Null value -> incomplete pair (no zero-dollar outlays target emitted).
    null_reg = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            base_ca_recips,
            _cms_avg_monthly_fact(st="ca", fips="06", value=None),
        ],
        target_period=2024,
        age_targets=True,
    )
    assert "cms_aca.oep2024.state_marketplace.ca.annualized_aptc_outlays" not in {
        s.name for s in null_reg.specs
    }

    # Genuine 0.0 -> valid finite non-negative zero-dollar target.
    zero_reg = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            base_ca_recips,
            _cms_avg_monthly_fact(st="ca", fips="06", value=0.0),
        ],
        target_period=2024,
        age_targets=True,
    )
    zero_specs = {s.name: s for s in zero_reg.specs}
    assert (
        zero_specs["cms_aca.oep2024.state_marketplace.ca.annualized_aptc_outlays"].value
        == 0.0
    )

    # Malformed string, NaN, negative, boolean, non-USD, missing unit, non-mean,
    # missing aggregation -> ValueError.
    for bad_kwargs in (
        {"value": "not-a-number"},
        {"value": float("nan")},
        {"value": -10.0},
        {"value": True},
        {"value": 500.0, "unit": "count"},
        {"value": 500.0, "unit": ""},
        {"value": 500.0, "aggregation_method": "sum"},
        {"value": 500.0, "aggregation_method": ""},
    ):
        with pytest.raises(ValueError, match="average_monthly_aptc"):
            compile_us_fiscal_target_registry(
                [
                    *packaged_reference_facts(),
                    base_ca_recips,
                    _cms_avg_monthly_fact(st="ca", fips="06", **bad_kwargs),
                ],
                target_period=2024,
                age_targets=True,
            )

    # Absent observed_measure.unit or absent aggregation block must also raise.
    missing_unit = _cms_avg_monthly_fact(st="ca", fips="06", value=500.0)
    missing_unit["observed_measure"].pop("unit", None)
    missing_agg = _cms_avg_monthly_fact(st="ca", fips="06", value=500.0)
    missing_agg.pop("aggregation", None)
    for absent_fact in (missing_unit, missing_agg):
        with pytest.raises(ValueError, match="average_monthly_aptc"):
            compile_us_fiscal_target_registry(
                [*packaged_reference_facts(), base_ca_recips, absent_fact],
                target_period=2024,
                age_targets=True,
            )

    # R3 P2-2 & R4 P2-2: aptc_recipients tagged with non-count unit (e.g. usd)
    # must raise whether paired with average_monthly_aptc OR unpaired.
    for extra in ([_cms_avg_monthly_fact(st="ca", fips="06", value=500.0)], []):
        with pytest.raises(ValueError, match="aptc_recipients.*'count' unit"):
            compile_us_fiscal_target_registry(
                [
                    *packaged_reference_facts(),
                    _cms_aptc_recipients_fact(
                        st="ca",
                        fips="06",
                        value=1_500_000,
                        period_value=2024,
                        unit="usd",
                    ),
                    *extra,
                ],
                target_period=2024,
                age_targets=True,
            )


def test_cms_aca_mixed_period_spellings_pair_and_rank_consistently() -> None:
    """Issue #1906 item 1: Ledger-supported CMS period spellings (``2024``,
    ``cy2024``, ``cy_2024``, ``calendar_year_2024``) rank above ``2023``,
    stay in one coherent cohort, pair across ``aptc_recipients`` and
    ``average_monthly_aptc``, and exclude future ``cy2025`` rows."""
    from microcosm.build.us_runtime.fiscal_targets import US_STATE_FIPS_TO_POSTAL

    sorted_states = sorted(US_STATE_FIPS_TO_POSTAL.items())
    national_soi = [
        _dynamic_ledger_fact(
            source_record_id="irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount",
            source_name="irs_soi",
            measure_id="premium_tax_credit_amount",
            value=53_910_175_000,
            period_value=2022,
            dimensions={"income_range": "all", "filing_status": "all"},
        ),
        _dynamic_ledger_fact(
            source_record_id="irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns",
            source_name="irs_soi",
            measure_id="premium_tax_credit_returns",
            value=7_841_370,
            period_value=2022,
            dimensions={"income_range": "all", "filing_status": "all"},
        ),
    ]

    # Case 1A: numeric 2023 (51 states + NY Bronze) vs cy2024 (CA-only) ranks
    # cy2024 higher, drops every 2023 CMS row, and preserves national TY2022 SOI.
    mixed_vintage_facts = [*packaged_reference_facts(), *national_soi]
    for idx, (fips, postal) in enumerate(sorted_states, 1):
        st = postal.lower()
        mixed_vintage_facts.append(
            _cms_aptc_recipients_fact(
                st=st,
                fips=fips,
                value=float(idx * 1_000),
                period_value=2023,
                record_set_id="cms_aca.oep2023.state_marketplace",
            )
        )
        mixed_vintage_facts.append(
            _cms_avg_monthly_fact(
                st=st,
                fips=fips,
                value=450.0,
                period_value=2023,
                record_set_id="cms_aca.oep2023.state_marketplace",
            )
        )
    mixed_vintage_facts.append(
        _dynamic_ledger_fact(
            source_record_id="cms_aca.oep2023.state_metal.ny.bronze_aptc_consumers",
            source_name="cms_aca",
            measure_id="bronze_aptc_consumers",
            value=100_000.0,
            period_value=2023,
            geography_level="state",
            geography_id="0400000US36",
            groupby_value_id="ny",
            layout_record_set_id="cms_aca.oep2023.state_metal",
        )
    )
    mixed_vintage_facts.extend(
        [
            _cms_aptc_recipients_fact(
                st="ca",
                fips="06",
                value=1_500_000.0,
                period_value="cy2024",
                record_set_id="cms_aca.oep2024.state_marketplace",
            ),
            _cms_avg_monthly_fact(
                st="ca",
                fips="06",
                value=600.0,
                period_value="cy2024",
                record_set_id="cms_aca.oep2024.state_marketplace",
            ),
        ]
    )
    mixed_vintage_reg = compile_us_fiscal_target_registry(
        mixed_vintage_facts,
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )
    mixed_vintage_specs = {spec.name: spec for spec in mixed_vintage_reg.specs}
    assert not any(
        spec.name.startswith("cms_aca.oep2023.") for spec in mixed_vintage_reg.specs
    )
    assert "cms_aca.oep2024.state_marketplace.ca.aptc_recipients" in mixed_vintage_specs
    assert mixed_vintage_specs[
        "cms_aca.oep2024.state_marketplace.ca.annualized_aptc_outlays"
    ].value == pytest.approx(1_500_000.0 * 600.0 * 12.0, rel=1e-12)
    assert (
        "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount"
        in mixed_vintage_specs
    )

    # Case 1B: Changing ONLY California's average_monthly_aptc spelling to
    # calendar_year_2024 / cy2024 / cy_2024 still pairs CA, emits both national
    # rollups, ages cleanly as source_equals_build, and drops stale national SOI.
    for alt_avg_spelling in ("calendar_year_2024", "cy2024", "cy_2024"):
        facts = [*packaged_reference_facts(), *national_soi]
        expected_recipients = 0.0
        expected_outlays = 0.0
        for idx, (fips, postal) in enumerate(sorted_states, 1):
            st = postal.lower()
            recipients = float(idx * 100)
            avg_monthly = float(400 + idx)
            expected_recipients += recipients
            expected_outlays += recipients * avg_monthly * 12.0
            facts.append(
                _cms_aptc_recipients_fact(
                    st=st, fips=fips, value=recipients, period_value=2024
                )
            )
            facts.append(
                _cms_avg_monthly_fact(
                    st=st,
                    fips=fips,
                    value=avg_monthly,
                    period_value=alt_avg_spelling if st == "ca" else 2024,
                )
            )
        reg = compile_us_fiscal_target_registry(
            facts, target_period=2024, age_targets=True
        )
        specs = {spec.name: spec for spec in reg.specs}
        assert "cms_aca.oep2024.state_marketplace.ca.annualized_aptc_outlays" in specs
        assert specs[
            "cms_aca.oep2024.state_marketplace.us.aptc_recipients"
        ].value == pytest.approx(expected_recipients, rel=1e-12)
        assert specs[
            "cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays"
        ].value == pytest.approx(expected_outlays, rel=1e-12)
        assert (
            specs[
                "cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays"
            ].metadata["aging_factor_source"]
            == "source_equals_build"
        )
        assert (
            "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount"
            not in specs
        )
        assert (
            "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns"
            not in specs
        )

    # Case 1C: Mixed spellings across both aptc_recipients AND average_monthly_aptc
    # across states stay in ONE cohort (even alongside a competing zz_alt cohort)
    # and emit deterministic national rollups.
    mixed_cohort_facts = [*packaged_reference_facts(), *national_soi]
    expected_recipients = 0.0
    expected_outlays = 0.0
    for idx, (fips, postal) in enumerate(sorted_states, 1):
        st = postal.lower()
        recipients = float(idx * 100)
        avg_monthly = 500.0
        expected_recipients += recipients
        expected_outlays += recipients * avg_monthly * 12.0
        recip_period: int | str = 2024
        avg_period: int | str = 2024
        if st == "ca":
            recip_period, avg_period = "cy2024", 2024
        elif st == "ny":
            recip_period, avg_period = "calendar_year_2024", "cy_2024"
        mixed_cohort_facts.append(
            _cms_aptc_recipients_fact(
                st=st, fips=fips, value=recipients, period_value=recip_period
            )
        )
        mixed_cohort_facts.append(
            _cms_avg_monthly_fact(
                st=st, fips=fips, value=avg_monthly, period_value=avg_period
            )
        )
        mixed_cohort_facts.append(
            _cms_aptc_recipients_fact(
                st=st,
                fips=fips,
                value=recipients,
                period_value=2024,
                record_set_id="cms_aca.oep2024.zz_alt",
            )
        )
        mixed_cohort_facts.append(
            _cms_avg_monthly_fact(
                st=st,
                fips=fips,
                value=700.0,
                period_value=2024,
                record_set_id="cms_aca.oep2024.zz_alt",
            )
        )
    mixed_cohort_reg = compile_us_fiscal_target_registry(
        mixed_cohort_facts, target_period=2024, age_targets=True
    )
    mixed_cohort_specs = {spec.name: spec for spec in mixed_cohort_reg.specs}
    assert not any(
        spec.name.startswith("cms_aca.oep2024.zz_alt.")
        for spec in mixed_cohort_reg.specs
    )
    assert mixed_cohort_specs[
        "cms_aca.oep2024.state_marketplace.us.aptc_recipients"
    ].value == pytest.approx(expected_recipients, rel=1e-12)
    assert mixed_cohort_specs[
        "cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays"
    ].value == pytest.approx(expected_outlays, rel=1e-12)
    assert (
        mixed_cohort_specs[
            "cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays"
        ].metadata["source_period"]
        == "2024"
    )

    # Case 1D: Conflicting average_monthly_aptc values across equivalent spellings
    # (2024 vs cy2024) for the same state & record set must raise ValueError.
    with pytest.raises(ValueError, match="Conflicting CMS ACA average_monthly_aptc"):
        compile_us_fiscal_target_registry(
            [
                *packaged_reference_facts(),
                _cms_aptc_recipients_fact(
                    st="ca", fips="06", value=1_500_000, period_value=2024
                ),
                _cms_avg_monthly_fact(
                    st="ca", fips="06", value=500.0, period_value=2024
                ),
                {
                    **_cms_avg_monthly_fact(
                        st="ca", fips="06", value=600.0, period_value="cy2024"
                    ),
                    "lineage": {
                        "source_record_id": (
                            "cms_aca.oep2024.state_marketplace.ca."
                            "average_monthly_aptc_alt"
                        )
                    },
                },
            ],
            target_period=2024,
            age_targets=True,
        )

    # Case 1E: Future cy2025 facts on a 2024 build are excluded by period cutoff.
    future_reg = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _cms_aptc_recipients_fact(
                st="ca", fips="06", value=1_500_000, period_value=2024
            ),
            _cms_avg_monthly_fact(st="ca", fips="06", value=500.0, period_value=2024),
            _cms_aptc_recipients_fact(
                st="ca",
                fips="06",
                value=2_000_000,
                period_value="cy2025",
                record_set_id="cms_aca.oep2025.state_marketplace",
            ),
            _cms_avg_monthly_fact(
                st="ca",
                fips="06",
                value=700.0,
                period_value="cy2025",
                record_set_id="cms_aca.oep2025.state_marketplace",
            ),
        ],
        target_period=2024,
        age_targets=True,
    )
    future_specs = {spec.name: spec for spec in future_reg.specs}
    assert not any(
        spec.name.startswith("cms_aca.oep2025.") for spec in future_reg.specs
    )
    assert future_specs[
        "cms_aca.oep2024.state_marketplace.ca.annualized_aptc_outlays"
    ].value == pytest.approx(1_500_000.0 * 500.0 * 12.0, rel=1e-12)

    # Case 1F (PR #1908 R1 P2-5): CMS period keys respect declared period.type.
    # An annual range "calendar_year_2024-25" must NOT pair with an invalid
    # month-typed "2024-25", and a calendar_year "2011-12" range must NOT pair
    # with a month-typed "2011-12".
    invalid_month_reg = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _cms_aptc_recipients_fact(
                st="ca",
                fips="06",
                value=1_500_000,
                period_value="calendar_year_2024-25",
                period_type="calendar_year",
            ),
            _cms_avg_monthly_fact(
                st="ca",
                fips="06",
                value=500.0,
                period_value="2024-25",
                period_type="month",
            ),
        ],
        target_period=2024,
        age_targets=True,
    )
    assert "cms_aca.oep2024.state_marketplace.ca.annualized_aptc_outlays" not in {
        spec.name for spec in invalid_month_reg.specs
    }

    ambiguous_type_reg = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _cms_aptc_recipients_fact(
                st="ca",
                fips="06",
                value=1_500_000,
                period_value="2011-12",
                period_type="calendar_year",
            ),
            _cms_avg_monthly_fact(
                st="ca",
                fips="06",
                value=500.0,
                period_value="2011-12",
                period_type="month",
            ),
        ],
        target_period=2024,
        age_targets=True,
    )
    assert "cms_aca.oep2024.state_marketplace.ca.annualized_aptc_outlays" not in {
        spec.name for spec in ambiguous_type_reg.specs
    }


def test_cms_aca_direct_country_aptc_recipients_reconciliation() -> None:
    """Issue #1906 item 2: Direct country CMS ACA ``aptc_recipients`` facts
    must reconcile with any 51-state cohort (conflicting values/units/periods
    raise loudly for both canonical and non-canonical names; matching values
    yield a single canonical national target with no duplicate count), while
    older country facts drop cleanly and standalone/partial-state country facts
    compile cleanly."""
    from microcosm.build.us_runtime.fiscal_targets import US_STATE_FIPS_TO_POSTAL

    sorted_states = sorted(US_STATE_FIPS_TO_POSTAL.items())
    national_soi = [
        _dynamic_ledger_fact(
            source_record_id="irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount",
            source_name="irs_soi",
            measure_id="premium_tax_credit_amount",
            value=53_910_175_000,
            period_value=2022,
            dimensions={"income_range": "all", "filing_status": "all"},
        ),
        _dynamic_ledger_fact(
            source_record_id="irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns",
            source_name="irs_soi",
            measure_id="premium_tax_credit_returns",
            value=7_841_370,
            period_value=2022,
            dimensions={"income_range": "all", "filing_status": "all"},
        ),
    ]

    def _state_51_facts(*, include_avg: bool = True) -> tuple[list[dict], float, float]:
        facts: list[dict] = [*packaged_reference_facts(), *national_soi]
        total_recips = 0.0
        total_outlays = 0.0
        for fips, postal in sorted_states:
            st = postal.lower()
            recipients = 100.0
            avg_monthly = 500.0
            total_recips += recipients
            total_outlays += recipients * avg_monthly * 12.0
            facts.append(
                _cms_aptc_recipients_fact(
                    st=st, fips=fips, value=recipients, period_value=2024
                )
            )
            if include_avg:
                facts.append(
                    _cms_avg_monthly_fact(
                        st=st, fips=fips, value=avg_monthly, period_value=2024
                    )
                )
        return facts, total_recips, total_outlays

    # Cases 2A & 2B: Conflicting direct country value (9,000 vs 51-state sum
    # 5,100) raises ValueError for BOTH canonical and alternate record-set names.
    for country_rs in (
        "cms_aca.oep2024.state_marketplace",
        "cms_aca.oep2024.national_alt",
    ):
        facts, _, _ = _state_51_facts(include_avg=True)
        facts.append(
            _cms_country_aptc_recipients_fact(
                value=9_000.0,
                period_value=2024,
                record_set_id=country_rs,
            )
        )
        with pytest.raises(
            ValueError, match="Conflicting direct country CMS ACA aptc_recipients"
        ):
            compile_us_fiscal_target_registry(
                facts, target_period=2024, age_targets=True
            )

    # Case 2C: Conflicting direct country value ALSO raises when 51 states have
    # no average_monthly_aptc facts at all.
    unpaired_facts, _, _ = _state_51_facts(include_avg=False)
    unpaired_facts.append(
        _cms_country_aptc_recipients_fact(value=9_000.0, period_value=2024)
    )
    with pytest.raises(
        ValueError, match="Conflicting direct country CMS ACA aptc_recipients"
    ):
        compile_us_fiscal_target_registry(
            unpaired_facts, target_period=2024, allow_unaged_dollar_targets=True
        )

    # Case 2D: Exact canonical name with MATCHING value (5,100 == 5,100) under
    # numeric 2024 OR cy2024 yields ONE canonical national target and supersedes
    # stale national TY2022 SOI PTC.
    for country_period in (2024, "cy2024"):
        facts, total_recips, total_outlays = _state_51_facts(include_avg=True)
        facts.append(
            _cms_country_aptc_recipients_fact(
                value=total_recips,
                period_value=country_period,
                record_set_id="cms_aca.oep2024.state_marketplace",
            )
        )
        reg = compile_us_fiscal_target_registry(
            facts, target_period=2024, age_targets=True
        )
        country_recips = [
            s
            for s in reg.specs
            if s.family == "cms_aca"
            and s.metadata.get("target_role") == "aca_ptc_recipients"
            and s.metadata.get("ledger_geography_level") == "country"
        ]
        assert len(country_recips) == 1
        assert (
            country_recips[0].name
            == "cms_aca.oep2024.state_marketplace.us.aptc_recipients"
        )
        assert country_recips[0].value == pytest.approx(total_recips, rel=1e-12)
        specs = {s.name: s for s in reg.specs}
        assert specs[
            "cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays"
        ].value == pytest.approx(total_outlays, rel=1e-12)
        assert (
            "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount"
            not in specs
        )
        assert (
            "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns"
            not in specs
        )

    # Case 2E: Non-canonical name with MATCHING value (5,100 == 5,100) retires
    # the redundant non-canonical country row and emits ONE canonical national
    # rollup recording the reconciled direct source_record_id.
    facts, total_recips, total_outlays = _state_51_facts(include_avg=True)
    facts.append(
        _cms_country_aptc_recipients_fact(
            value=total_recips,
            period_value=2024,
            record_set_id="cms_aca.oep2024.national_alt",
        )
    )
    alt_match_reg = compile_us_fiscal_target_registry(
        facts, target_period=2024, age_targets=True
    )
    alt_match_country_recips = [
        s
        for s in alt_match_reg.specs
        if s.family == "cms_aca"
        and s.metadata.get("target_role") == "aca_ptc_recipients"
        and s.metadata.get("ledger_geography_level") == "country"
    ]
    assert len(alt_match_country_recips) == 1
    assert (
        alt_match_country_recips[0].name
        == "cms_aca.oep2024.state_marketplace.us.aptc_recipients"
    )
    assert alt_match_country_recips[0].value == pytest.approx(total_recips, rel=1e-12)
    assert (
        alt_match_country_recips[0].metadata["reconciled_direct_source_record_ids"]
        == "cms_aca.oep2024.national_alt.us.aptc_recipients"
    )
    alt_match_specs = {s.name: s for s in alt_match_reg.specs}
    assert "cms_aca.oep2024.national_alt.us.aptc_recipients" not in alt_match_specs
    assert alt_match_specs[
        "cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays"
    ].value == pytest.approx(total_outlays, rel=1e-12)
    assert (
        "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns"
        not in alt_match_specs
    )

    # Case 2F: Bad unit or negative/NaN direct country value raises loudly even
    # when standalone with no state facts.
    for bad_kwargs in (
        {"value": 5_100.0, "unit": "usd"},
        {"value": -100.0, "unit": "count"},
        {"value": float("nan"), "unit": "count"},
    ):
        with pytest.raises(ValueError, match="aptc_recipients"):
            compile_us_fiscal_target_registry(
                [
                    *packaged_reference_facts(),
                    _cms_country_aptc_recipients_fact(**bad_kwargs),
                ],
                target_period=2024,
                age_targets=True,
            )

    # Case 2G: Empty period, mismatched range period (2024-25 vs scalar 2024),
    # or dimension-filtered direct country fact alongside 51 paired states
    # raises ValueError instead of shadowing or duplicating.
    empty_period_facts, total_recips, _ = _state_51_facts(include_avg=True)
    empty_period_facts.append(
        _cms_country_aptc_recipients_fact(value=total_recips, period_value="")
    )
    with pytest.raises(ValueError, match="source_period"):
        compile_us_fiscal_target_registry(
            empty_period_facts, target_period=2024, age_targets=True
        )

    range_period_facts, total_recips, _ = _state_51_facts(include_avg=True)
    range_period_facts.append(
        _cms_country_aptc_recipients_fact(value=total_recips, period_value="2024-25")
    )
    with pytest.raises(ValueError, match="different period"):
        compile_us_fiscal_target_registry(
            range_period_facts, target_period=2024, age_targets=True
        )

    filtered_facts, total_recips, _ = _state_51_facts(include_avg=True)
    filtered_facts.append(
        _cms_country_aptc_recipients_fact(
            value=total_recips,
            period_value=2024,
            dimensions={"metal_tier": "silver"},
        )
    )
    with pytest.raises(ValueError, match="dimension/universe filters"):
        compile_us_fiscal_target_registry(
            filtered_facts, target_period=2024, age_targets=True
        )

    # Case 2H: Older-period direct country fact (cy2023) alongside 2024 states
    # is cleanly dropped by vintage filtering so 2024 rollups emit cleanly.
    older_country_facts, total_recips, total_outlays = _state_51_facts(include_avg=True)
    older_country_facts.append(
        _cms_country_aptc_recipients_fact(
            value=9_000.0,
            period_value="cy2023",
            record_set_id="cms_aca.oep2023.state_marketplace",
        )
    )
    older_reg = compile_us_fiscal_target_registry(
        older_country_facts, target_period=2024, age_targets=True
    )
    older_specs = {s.name: s for s in older_reg.specs}
    assert "cms_aca.oep2023.state_marketplace.us.aptc_recipients" not in older_specs
    assert older_specs[
        "cms_aca.oep2024.state_marketplace.us.aptc_recipients"
    ].value == pytest.approx(total_recips, rel=1e-12)
    assert older_specs[
        "cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays"
    ].value == pytest.approx(total_outlays, rel=1e-12)

    # Case 2I: Non-conflicting standalone direct country fact (country-only AND
    # partial CA-only state feed) compiles cleanly and preserves national SOI.
    for extra_states in (
        [],
        [
            _cms_aptc_recipients_fact(
                st="ca", fips="06", value=1_500_000.0, period_value=2024
            ),
            _cms_avg_monthly_fact(st="ca", fips="06", value=500.0, period_value=2024),
        ],
    ):
        standalone_reg = compile_us_fiscal_target_registry(
            [
                *packaged_reference_facts(),
                *national_soi,
                *extra_states,
                _cms_country_aptc_recipients_fact(
                    value=19_743_689.0, period_value=2024
                ),
            ],
            target_period=2024,
            allow_unaged_dollar_targets=True,
        )
        standalone_specs = {s.name: s for s in standalone_reg.specs}
        assert (
            standalone_specs[
                "cms_aca.oep2024.state_marketplace.us.aptc_recipients"
            ].value
            == 19_743_689.0
        )
        assert (
            "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount"
            in standalone_specs
        )
        assert (
            "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns"
            in standalone_specs
        )

    # Case 2J: Multiple direct country facts without a 51-state cohort:
    # conflicting values raise ValueError; matching values deduplicate to the
    # canonical national name.
    with pytest.raises(
        ValueError, match="Conflicting direct country CMS ACA aptc_recipients"
    ):
        compile_us_fiscal_target_registry(
            [
                *packaged_reference_facts(),
                _cms_country_aptc_recipients_fact(
                    value=5_100.0,
                    period_value=2024,
                    record_set_id="cms_aca.oep2024.state_marketplace",
                    groupby_value_id="us",
                ),
                _cms_country_aptc_recipients_fact(
                    value=9_000.0,
                    period_value=2024,
                    record_set_id="cms_aca.oep2024.national_alt",
                    groupby_value_id="national",
                ),
            ],
            target_period=2024,
            age_targets=True,
        )

    dedup_reg = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _cms_country_aptc_recipients_fact(
                value=5_100.0,
                period_value=2024,
                record_set_id="cms_aca.oep2024.national_alt",
                groupby_value_id="national",
            ),
            _cms_country_aptc_recipients_fact(
                value=5_100.0,
                period_value="cy2024",
                record_set_id="cms_aca.oep2024.state_marketplace",
                groupby_value_id="us",
            ),
        ],
        target_period=2024,
        age_targets=True,
    )
    dedup_country = [
        s
        for s in dedup_reg.specs
        if s.family == "cms_aca"
        and s.metadata.get("target_role") == "aca_ptc_recipients"
        and s.metadata.get("ledger_geography_level") == "country"
    ]
    assert len(dedup_country) == 1
    assert (
        dedup_country[0].name == "cms_aca.oep2024.state_marketplace.us.aptc_recipients"
    )
    assert (
        dedup_country[0].metadata["reconciled_direct_source_record_ids"]
        == "cms_aca.oep2024.national_alt.us.aptc_recipients"
    )

    # Case 2K (PR #1908 R1 P2-1): Conflicting 2024 country rows sharing the
    # same groupby_value_id ("us") MUST raise ValueError in BOTH feed orders.
    canonical_match = _cms_country_aptc_recipients_fact(
        value=5_100.0,
        period_value=2024,
        record_set_id="cms_aca.oep2024.state_marketplace",
        groupby_value_id="us",
    )
    alt_conflict = _cms_country_aptc_recipients_fact(
        value=9_000.0,
        period_value=2024,
        record_set_id="cms_aca.oep2024.national_alt",
        groupby_value_id="us",
    )
    for country_pair in (
        [canonical_match, alt_conflict],
        [alt_conflict, canonical_match],
    ):
        facts, _, _ = _state_51_facts(include_avg=True)
        facts.extend(country_pair)
        with pytest.raises(
            ValueError, match="Conflicting direct country CMS ACA aptc_recipients"
        ):
            compile_us_fiscal_target_registry(
                facts, target_period=2024, age_targets=True
            )

    # Case 2L (PR #1908 R1 P3-1): Agreeing canonical + alternate country rows
    # sharing groupby_value_id="us" alongside 51 paired states retire the
    # alternate row and record reconciled_direct_source_record_ids on the kept
    # canonical target in BOTH feed orders.
    alt_match = _cms_country_aptc_recipients_fact(
        value=5_100.0,
        period_value=2024,
        record_set_id="cms_aca.oep2024.national_alt",
        groupby_value_id="us",
    )
    for country_pair in ([canonical_match, alt_match], [alt_match, canonical_match]):
        facts, total_recips, _ = _state_51_facts(include_avg=True)
        facts.extend(country_pair)
        reg = compile_us_fiscal_target_registry(
            facts, target_period=2024, age_targets=True
        )
        country_specs = [
            s
            for s in reg.specs
            if s.family == "cms_aca"
            and s.metadata.get("target_role") == "aca_ptc_recipients"
            and s.metadata.get("ledger_geography_level") == "country"
        ]
        assert len(country_specs) == 1
        assert (
            country_specs[0].name
            == "cms_aca.oep2024.state_marketplace.us.aptc_recipients"
        )
        assert country_specs[0].value == pytest.approx(total_recips, rel=1e-12)
        assert (
            country_specs[0].metadata["reconciled_direct_source_record_ids"]
            == "cms_aca.oep2024.national_alt.us.aptc_recipients"
        )

    # Case 2M (PR #1908 R1 P2-2): (a) With no monthly averages, a complete
    # 51-state alternate cohort outranks a 1-state canonical CA cohort so a
    # conflicting 9,000 country count still raises ValueError; (b) an
    # unparseable country period ("oep-unknown") is preserved through vintage
    # filtering and explicitly rejected against the 51-state cohort.
    unpaired_competing_facts = [
        *packaged_reference_facts(),
        _cms_aptc_recipients_fact(
            st="ca",
            fips="06",
            value=100.0,
            period_value=2024,
            record_set_id="cms_aca.oep2024.state_marketplace",
        ),
        *[
            _cms_aptc_recipients_fact(
                st=postal.lower(),
                fips=fips,
                value=100.0,
                period_value=2024,
                record_set_id="cms_aca.oep2024.alt_complete",
            )
            for fips, postal in sorted_states
        ],
        _cms_country_aptc_recipients_fact(value=9_000.0, period_value=2024),
    ]
    with pytest.raises(
        ValueError, match="Conflicting direct country CMS ACA aptc_recipients"
    ):
        compile_us_fiscal_target_registry(
            unpaired_competing_facts,
            target_period=2024,
            allow_unaged_dollar_targets=True,
        )

    unparseable_country_facts, total_recips, _ = _state_51_facts(include_avg=True)
    unparseable_country_facts.append(
        _cms_country_aptc_recipients_fact(
            value=total_recips,
            period_value="oep-unknown",
        )
    )
    with pytest.raises(ValueError, match="oep-unknown"):
        compile_us_fiscal_target_registry(
            unparseable_country_facts, target_period=2024, age_targets=True
        )

    # Case 2N (PR #1908 R1 P2-3): With 51 canonical state counts and 0 or 1
    # monthly average, an agreeing alternate country row is canonicalized onto
    # cms_aca.oep2024.state_marketplace.us.aptc_recipients so exact critical-
    # target matching sees it, while national TY2022 SOI stays intact (no
    # national outlays).
    for extra_avg in (
        [],
        [_cms_avg_monthly_fact(st="ca", fips="06", value=500.0, period_value=2024)],
    ):
        facts, total_recips, _ = _state_51_facts(include_avg=False)
        facts.extend(extra_avg)
        facts.append(
            _cms_country_aptc_recipients_fact(
                value=total_recips,
                period_value=2024,
                record_set_id="cms_aca.oep2024.national_alt",
            )
        )
        reg = compile_us_fiscal_target_registry(
            facts, target_period=2024, allow_unaged_dollar_targets=True
        )
        specs = {s.name: s for s in reg.specs}
        assert "cms_aca.oep2024.national_alt.us.aptc_recipients" not in specs
        assert "cms_aca.oep2024.state_marketplace.us.aptc_recipients" in specs
        nat_spec = specs["cms_aca.oep2024.state_marketplace.us.aptc_recipients"]
        assert nat_spec.value == pytest.approx(total_recips, rel=1e-12)
        assert (
            nat_spec.metadata["reconciled_direct_source_record_ids"]
            == "cms_aca.oep2024.national_alt.us.aptc_recipients"
        )
        assert (
            "cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays" not in specs
        )
        assert (
            "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns" in specs
        )

    # Case 2O (PR #1908 R1 P2-4): A layout.groupby_dimension slice
    # ("metal_tier" = "silver") is rejected for BOTH canonical and alternate
    # record-set names even when values agree, while a genuine national
    # geography total ("cms_aca.state_abrvtn" = "us") reconciles cleanly.
    for country_rs in (
        "cms_aca.oep2024.state_marketplace",
        "cms_aca.oep2024.national_alt",
    ):
        facts, total_recips, _ = _state_51_facts(include_avg=True)
        facts.append(
            _cms_country_aptc_recipients_fact(
                value=total_recips,
                period_value=2024,
                record_set_id=country_rs,
                groupby_dimension="metal_tier",
                groupby_value_id="silver",
            )
        )
        with pytest.raises(ValueError, match="dimension/universe filters"):
            compile_us_fiscal_target_registry(
                facts, target_period=2024, age_targets=True
            )

    geo_total_facts, total_recips, _ = _state_51_facts(include_avg=True)
    geo_total_facts.append(
        _cms_country_aptc_recipients_fact(
            value=total_recips,
            period_value=2024,
            record_set_id="cms_aca.oep2024.state_marketplace",
            groupby_dimension="cms_aca.state_abrvtn",
            groupby_value_id="us",
        )
    )
    geo_total_reg = compile_us_fiscal_target_registry(
        geo_total_facts, target_period=2024, age_targets=True
    )
    geo_total_specs = {s.name: s for s in geo_total_reg.specs}
    assert geo_total_specs[
        "cms_aca.oep2024.state_marketplace.us.aptc_recipients"
    ].value == pytest.approx(total_recips, rel=1e-12)


def test_soi_ctc_targets_expose_allowed_nonrefundable_basis() -> None:
    amount_source_record_id = "irs_soi.ty2022.historic_table_2.us.all.ctc_amount"
    returns_source_record_id = "irs_soi.ty2022.historic_table_2.us.all.ctc_claims"
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=amount_source_record_id,
                source_name="irs_soi",
                measure_id="ctc_amount",
                value=82_863_353_000,
                period_value=2022,
                dimensions={"income_range": "all", "filing_status": "all"},
            ),
            _dynamic_ledger_fact(
                source_record_id=returns_source_record_id,
                source_name="irs_soi",
                measure_id="ctc_claims",
                value=38_068_980,
                period_value=2022,
                dimensions={"income_range": "all", "filing_status": "all"},
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    amount = specs[amount_source_record_id]
    assert amount.family == "irs_soi"
    assert amount.metadata["target_role"] == "ctc_total"
    assert amount.metadata["variable"] == "ctc"
    assert amount.metadata["materializer"] == "irs_soi_slice"
    assert amount.metadata["measure_mode"] == "sum"
    assert amount.metadata["base_variables"] == "ctc,ctc_limiting_tax_liability"
    assert "base_variable" not in amount.metadata
    assert "count" not in amount.metadata

    returns = specs[returns_source_record_id]
    assert returns.family == "irs_soi"
    assert returns.metadata["variable"] == "ctc"
    assert returns.metadata["materializer"] == "irs_soi_slice"
    assert returns.metadata["measure_mode"] == "indicator_sum"
    assert returns.metadata["base_variables"] == "ctc,ctc_limiting_tax_liability"
    assert "count" not in returns.metadata


def test_soi_eitc_child_record_set_metadata_reaches_compiled_target() -> None:
    source_record_id = (
        "irs_soi.ty2024.table_2_5.eitc_by_agi_children.no_qualifying_children."
        "25k_to_30k.eitc_total"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=source_record_id,
                source_name="irs_soi",
                measure_id="eitc_total",
                value=535_000,
                period_value=2024,
                dimensions={"income_range": "25k_to_30k", "filing_status": "all"},
                universe_constraints=[
                    {
                        "variable": "adjusted_gross_income",
                        "operator": ">=",
                        "value": 25_000,
                    },
                    {
                        "variable": "adjusted_gross_income",
                        "operator": "<",
                        "value": 30_000,
                    },
                ],
                layout_record_set_id=(
                    "irs_soi.ty2024.table_2_5.eitc_by_agi_children."
                    "no_qualifying_children"
                ),
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    spec = specs[source_record_id]
    assert spec.family == "irs_soi"
    assert spec.metadata["variable"] == "eitc"
    assert spec.metadata["agi_lower_bound"] == "25000.0"
    assert spec.metadata["agi_upper_bound"] == "30000.0"
    assert spec.metadata["ledger_filter_income_range"] == "25k_to_30k"
    assert spec.metadata["ledger_layout_record_set_id"] == (
        "irs_soi.ty2024.table_2_5.eitc_by_agi_children.no_qualifying_children"
    )


def test_cross_period_soi_eitc_decomposition_uprates_to_active_total() -> None:
    amount_source_record_id = (
        "irs_soi.ty2023.table_2_5.eitc_by_agi_children.one_qualifying_child."
        "25k_to_30k.eitc_total"
    )
    returns_source_record_id = (
        "irs_soi.ty2023.table_2_5.eitc_by_agi_children.one_qualifying_child."
        "25k_to_30k.eitc_returns"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_eitc_total_fact(
                2024,
                measure_id="total_earned_income_credit_amount",
                value=1_200,
            ),
            _soi_eitc_total_fact(
                2024,
                measure_id="total_earned_income_credit_returns",
                value=60,
            ),
            *_soi_eitc_child_total_facts(2023, measure_id="eitc_total"),
            *_soi_eitc_child_total_facts(2023, measure_id="eitc_returns"),
            _soi_eitc_child_fact(
                2023,
                source_record_id=amount_source_record_id,
                measure_id="eitc_total",
                value=25,
            ),
            _soi_eitc_child_fact(
                2023,
                source_record_id=returns_source_record_id,
                measure_id="eitc_returns",
                value=10,
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    amount = specs[amount_source_record_id]
    assert amount.value == 30
    assert amount.metadata["requires_total_eitc_uprating"] == "true"
    assert amount.metadata["uprating_index"] == "total_eitc_amount"
    assert amount.metadata["uprating_from_period"] == "2023"
    assert amount.metadata["uprating_to_period"] == "2024"
    assert amount.metadata["uprating_factor"] == "1.2"

    returns = specs[returns_source_record_id]
    assert returns.value == 12
    assert returns.metadata["requires_total_eitc_uprating"] == "true"
    assert returns.metadata["uprating_index"] == "total_eitc_returns"
    assert returns.metadata["uprating_factor"] == "1.2"

    scaled_child_total = specs[
        "irs_soi.ty2023.table_2_5.eitc_by_agi_children."
        "one_qualifying_child.total.eitc_total"
    ]
    assert scaled_child_total.value == 240
    assert scaled_child_total.metadata["uprating_factor"] == "1.2"


@pytest.mark.usefixtures("table_4_3_universe_bridge")
def test_stale_soi_taxable_interest_family_rebases_to_pub1304_national_control() -> (
    None
):
    # microcosm#489 adjudication: HT2 is a correct TY2022 photo (Table 1.4
    # TY2022 $133.597B vs HT2 $133.122B, -0.36%), but taxable interest grew
    # x2.349 to TY2023 ($313.813B, 22in14ar.xls -> 23in14ar.xls) while the
    # family aged on the CBO AGI default (x1.1203). Stale HT2 interest rows
    # are therefore SHARES to rebase onto the latest Pub 1304-class national
    # actual — the capital-gains doctrine — never hard old-year totals.
    facts = [
        *packaged_reference_facts(),
        _soi_taxable_interest_fact(
            2022,
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.us.all.taxable_interest_amount"
            ),
            value=100_000_000_000,
        ),
        _soi_taxable_interest_fact(
            2022,
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.us.all.taxable_interest_returns"
            ),
            measure_id="taxable_interest_returns",
            value=10_000_000,
        ),
        _soi_taxable_interest_fact(
            2022,
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.us.200k_to_500k."
                "taxable_interest_amount"
            ),
            value=20_000_000_000,
            income_range="200k_to_500k",
            lower=200_000,
            upper=500_000,
        ),
        _soi_taxable_interest_fact(
            2022,
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.us.200k_to_500k."
                "taxable_interest_returns"
            ),
            measure_id="taxable_interest_returns",
            value=2_000_000,
            income_range="200k_to_500k",
            lower=200_000,
            upper=500_000,
        ),
        _soi_taxable_interest_fact(
            2022,
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.state_broad.ca.all."
                "taxable_interest_amount"
            ),
            value=25_000_000_000,
            geography_level="state",
            geography_id="0400000US06",
            layout_record_set_id=("irs_soi.ty2022.historic_table_2.state_broad.ca"),
        ),
        _soi_taxable_interest_fact(
            2022,
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.state_agi.ca.100k_to_200k."
                "taxable_interest_amount"
            ),
            value=4_000_000_000,
            income_range="100k_to_200k",
            lower=100_000,
            upper=200_000,
            geography_level="state",
            geography_id="0400000US06",
            layout_record_set_id="irs_soi.ty2022.historic_table_2.state_agi.ca",
        ),
        # The active Pub 1304 national actual (Table 4.3, all returns
        # excluding dependents — the only Pub 1304 interest total in the
        # v9.2 feed; the dependent sliver is 0.22% of amount / 2.0% of
        # returns at TY2023, quantified from 23in14ar.xls vs 23in43ts.xls).
        _soi_taxable_interest_fact(
            2023,
            source_record_id=(
                "irs_soi.ty2023.table_4_3.all_returns_excluding_dependents."
                "all.taxable_interest_amount"
            ),
            value=235_000_000_000,
            layout_record_set_id=(
                "irs_soi.ty2023.table_4_3.all_returns_excluding_dependents"
            ),
        ),
        _soi_taxable_interest_fact(
            2023,
            source_record_id=(
                "irs_soi.ty2023.table_4_3.all_returns_excluding_dependents."
                "all.taxable_interest_returns"
            ),
            measure_id="taxable_interest_returns",
            value=11_000_000,
            layout_record_set_id=(
                "irs_soi.ty2023.table_4_3.all_returns_excluding_dependents"
            ),
        ),
    ]

    registry = compile_us_fiscal_target_registry(
        facts, target_period=2024, allow_unaged_dollar_targets=True
    )

    specs = {spec.name: spec for spec in registry.specs}
    # The stale HT2 national all-AGI rows retire: the live Pub 1304 national
    # row owns the national concept (keeping a rebased copy would double it —
    # the certified Build N surface carried both at $149.1B vs $340.4B, the
    # +128% frozen row of microcosm#489).
    assert "irs_soi.ty2022.historic_table_2.us.all.taxable_interest_amount" not in specs
    assert (
        "irs_soi.ty2022.historic_table_2.us.all.taxable_interest_returns" not in specs
    )
    # The live Pub 1304 national row is the compiled national target.
    national = specs[
        "irs_soi.ty2023.table_4_3.all_returns_excluding_dependents.all."
        "taxable_interest_amount"
    ]
    assert national.value == 235_000_000_000

    us_bin = specs[
        "irs_soi.ty2022.historic_table_2.us.200k_to_500k.taxable_interest_amount"
    ]
    ca_broad = specs[
        "irs_soi.ty2022.historic_table_2.state_broad.ca.all.taxable_interest_amount"
    ]
    ca_bin = specs[
        "irs_soi.ty2022.historic_table_2.state_agi.ca.100k_to_200k."
        "taxable_interest_amount"
    ]
    us_bin_returns = specs[
        "irs_soi.ty2022.historic_table_2.us.200k_to_500k.taxable_interest_returns"
    ]
    # One NATIONAL realized factor for every stale row — 2.35 = 235/100 —
    # preserving TY2022 cross-sectional shares (state rows included; the
    # capital-gains x0.7719 precedent).
    assert us_bin.value == 47_000_000_000
    assert ca_broad.value == 58_750_000_000
    assert ca_bin.value == 9_400_000_000
    assert us_bin_returns.value == 2_200_000
    assert us_bin.metadata["uprating_index"] == (
        "national_control_taxable_interest_amount"
    )
    assert us_bin.metadata["uprating_factor"] == "2.35"
    assert us_bin.metadata["uprating_from_period"] == "2022"
    # The rebase lands at the CONTROL's period; target aging owns the
    # remaining links (the #488 chain-completion law).
    assert us_bin.metadata["uprating_to_period"] == "2023"
    assert us_bin.metadata["uprating_index_source_period"] == "2023"
    assert us_bin.metadata["uprating_index_source_record_id"] == (
        "irs_soi.ty2023.table_4_3.all_returns_excluding_dependents.all."
        "taxable_interest_amount"
    )
    assert us_bin.metadata["stale_distribution_rebased_to_active_total"] == "true"
    # The control is of another universe, by the bridge that the pair
    # declared until the re-pin to Chronicle 00151520 (row 2 of
    # microcosm#1760; the fixture declares it).
    # The US bin is a part of its own file's total: it keeps its share of it.
    assert us_bin.metadata[CONTROL_KEY].startswith("newer_national_soi_control")
    assert us_bin.metadata["soi_share_total_source_record_id"] == (
        "irs_soi.ty2022.historic_table_2.us.all.taxable_interest_amount"
    )
    assert ca_broad.metadata["uprating_factor"] == "2.35"
    assert ca_bin.metadata["uprating_factor"] == "2.35"
    assert us_bin_returns.metadata["uprating_index"] == (
        "national_control_taxable_interest_returns"
    )
    assert us_bin_returns.metadata["uprating_factor"] == "1.1"
    assert us_bin.metadata["requires_total_soi_uprating"] == "true"


def test_stale_soi_taxable_interest_ignores_itemized_universe_controls() -> None:
    # Table 2.1's itemized-only total is a genuinely different population
    # (9.5M of 49.5M interest returns at TY2023) — never a rebase control,
    # and never a reason to move the family.
    source_record_id = (
        "irs_soi.ty2022.historic_table_2.us.200k_to_500k.taxable_interest_amount"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_taxable_interest_fact(
                2022,
                source_record_id=(
                    "irs_soi.ty2022.historic_table_2.us.all.taxable_interest_amount"
                ),
                value=300_000_000_000,
            ),
            _with_feed_universe(
                _soi_taxable_interest_fact(
                    2023,
                    source_record_id=(
                        "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
                        "taxable_interest_amount"
                    ),
                    value=165_000_000_000,
                    layout_record_set_id=(
                        "irs_soi.ty2023.table_2_1.itemized_all_returns"
                    ),
                )
            ),
            _soi_taxable_interest_fact(
                2022,
                source_record_id=source_record_id,
                value=21_000_000_000,
                income_range="200k_to_500k",
                lower=200_000,
                upper=500_000,
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    spec = specs[source_record_id]
    assert spec.value == 21_000_000_000
    assert "uprating_factor" not in spec.metadata
    assert "stale_distribution_rebased_to_active_total" not in spec.metadata


def test_stale_soi_taxable_interest_without_control_keeps_source_values() -> None:
    # No Pub 1304-class national actual in the feed: stale rows stay at
    # their source values and the generic CBO aging chain owns projection —
    # the pre-identification behaviour, kept deliberately (a feed without
    # the anchor has nothing better).
    source_record_id = (
        "irs_soi.ty2022.historic_table_2.us.200k_to_500k.taxable_interest_amount"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_taxable_interest_fact(
                2022,
                source_record_id=(
                    "irs_soi.ty2022.historic_table_2.us.all.taxable_interest_amount"
                ),
                value=300_000_000_000,
            ),
            _soi_taxable_interest_fact(
                2022,
                source_record_id=source_record_id,
                value=21_000_000_000,
                income_range="200k_to_500k",
                lower=200_000,
                upper=500_000,
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    spec = specs[source_record_id]
    assert spec.value == 21_000_000_000
    assert "uprating_factor" not in spec.metadata
    assert "irs_soi.ty2022.historic_table_2.us.all.taxable_interest_amount" in specs


def test_cross_period_soi_taxable_interest_open_ended_agi_slice_without_dimension_is_kept() -> (
    None
):
    source_record_id = (
        "irs_soi.ty2022.historic_table_2.us.500k_plus.taxable_interest_amount"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_taxable_interest_fact(
                2022,
                source_record_id=(
                    "irs_soi.ty2022.historic_table_2.us.all.taxable_interest_amount"
                ),
                value=300_000_000_000,
            ),
            _dynamic_ledger_fact(
                source_record_id=source_record_id,
                source_name="irs_soi",
                measure_id="taxable_interest_amount",
                value=90_000_000_000,
                period_value=2022,
                dimensions={"filing_status": "all"},
                universe_constraints=[
                    {
                        "variable": "adjusted_gross_income",
                        "operator": ">=",
                        "value": 500_000,
                    }
                ],
                layout_record_set_id="irs_soi.ty2022.historic_table_2.us",
                groupby_dimension="us:statutes/26/62#adjusted_gross_income",
                groupby_value_id="500k_plus",
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    spec = specs[source_record_id]
    assert spec.value == 90_000_000_000
    assert spec.metadata["agi_lower_bound"] == "500000.0"
    assert spec.metadata["agi_upper_bound"] == "inf"
    assert spec.metadata["requires_total_soi_uprating"] == "true"
    assert "uprating_factor" not in spec.metadata


def test_rebased_taxable_interest_rows_age_the_remaining_links_to_build() -> None:
    # The chain-completion law for the interest family: a row rebased to a
    # TY2023 control receives exactly the control->build link — the CBO AGI
    # default, taxable interest's documented aging series — so the rebased
    # family and the TY2023-sourced national row project the same 2024
    # quantity (microcosm#488 doctrine, microcosm#489 adjudication).
    from microcosm.build.us_runtime.target_aging import age_us_dollar_targets
    from microcosm.calibrate import TargetRegistry, TargetSpec

    rebased = TargetSpec(
        name="state_interest_slice",
        entity="household",
        measure="state_interest_slice",
        value=100_000_000_000.0,
        period=2024,
        source="irs_soi",
        family="irs_soi",
        metadata={
            "measure_mode": "sum",
            "source_period": "2022",
            "source_measure_id": "taxable_interest_amount",
            "ledger_source_record_id": "state_interest_slice",
            "uprating_factor": "2.3521",
            "uprating_from_period": "2022",
            "uprating_to_period": "2023",
        },
    )
    registry = TargetRegistry([rebased], country="us")
    facts = (
        _cbo_income_source_projection_fact(
            2023, "adjusted_gross_income", value=15_000_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2024, "adjusted_gross_income", value=16_308_240_000_000
        ),
    )

    aged = age_us_dollar_targets(registry, facts, target_period=2024)
    spec = aged.specs[0]
    expected_factor = 16_308_240_000_000 / 15_000_000_000_000
    assert abs(spec.value - 100_000_000_000.0 * expected_factor) < 1e-3
    assert spec.metadata["basis"] == "projection"
    assert abs(float(spec.metadata["aging_factor"]) - expected_factor) < 1e-12
    # Aged from the CONTROL period, not the original source period — the
    # rebase covered 2022->2023, aging covers 2023->2024, nothing twice.
    assert spec.metadata["source_period"] == "2023"


def test_cross_period_bounded_non_ht2_taxable_interest_slice_is_not_compiled() -> None:
    # The rescue that lets cross-period HT2 interest slices compile is scoped
    # to exactly the population the rebase pass normalizes. A bounded
    # interest slice from any OTHER table would compile flagged but never
    # rebase — a silent stale hard target, the microcosm#489 disease — so the
    # cross-period gate drops it instead (sol review finding 2).
    stale_bounded_non_ht2 = (
        "irs_soi.ty2022.table_2_1.itemized_all_returns.200k_to_500k."
        "taxable_interest_amount"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_taxable_interest_fact(
                2022,
                source_record_id=stale_bounded_non_ht2,
                value=9_000_000_000,
                income_range="200k_to_500k",
                lower=200_000,
                upper=500_000,
                layout_record_set_id=("irs_soi.ty2022.table_2_1.itemized_all_returns"),
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )
    assert stale_bounded_non_ht2 not in {spec.name for spec in registry.specs}


@pytest.mark.usefixtures("table_4_3_universe_bridge")
def test_compiled_interest_family_ages_coherently_end_to_end() -> None:
    # End-to-end chain-completion: COMPILED specs (not hand-built metadata)
    # run through the real ager; the rebased bin and the live Pub 1304
    # national row receive the same remaining 2023->2024 link — the CBO AGI
    # default, taxable interest's documented aging series — so the family
    # projects one coherent 2024 quantity (sol review finding 7).
    from microcosm.build.us_runtime.target_aging import age_us_dollar_targets

    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_taxable_interest_fact(
                2022,
                source_record_id=(
                    "irs_soi.ty2022.historic_table_2.us.all.taxable_interest_amount"
                ),
                value=100_000_000_000,
            ),
            _soi_taxable_interest_fact(
                2022,
                source_record_id=(
                    "irs_soi.ty2022.historic_table_2.us.200k_to_500k."
                    "taxable_interest_amount"
                ),
                value=20_000_000_000,
                income_range="200k_to_500k",
                lower=200_000,
                upper=500_000,
            ),
            _soi_taxable_interest_fact(
                2023,
                source_record_id=(
                    "irs_soi.ty2023.table_4_3.all_returns_excluding_dependents."
                    "all.taxable_interest_amount"
                ),
                value=235_000_000_000,
                layout_record_set_id=(
                    "irs_soi.ty2023.table_4_3.all_returns_excluding_dependents"
                ),
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )
    facts = (
        _cbo_income_source_projection_fact(
            2023, "adjusted_gross_income", value=15_000_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2024, "adjusted_gross_income", value=16_500_000_000_000
        ),
    )
    aged = age_us_dollar_targets(registry, facts, target_period=2024)
    specs = {spec.name: spec for spec in aged.specs}
    agi_link = 16_500_000_000_000 / 15_000_000_000_000
    bin_spec = specs[
        "irs_soi.ty2022.historic_table_2.us.200k_to_500k.taxable_interest_amount"
    ]
    national = specs[
        "irs_soi.ty2023.table_4_3.all_returns_excluding_dependents.all."
        "taxable_interest_amount"
    ]
    assert abs(bin_spec.value - 47_000_000_000 * agi_link) < 1e-3
    assert abs(national.value - 235_000_000_000 * agi_link) < 1e-3
    # Identical remaining link on both — the bin stays an exact share of the
    # national row after aging (nothing aged twice, nothing skipped).
    assert abs(bin_spec.value / national.value - 0.2) < 1e-12


def test_stale_soi_capital_gains_state_rows_rebase_to_newer_national_total() -> None:
    facts = [
        *packaged_reference_facts(),
        _soi_capital_gains_fact(
            2022,
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.us.all.net_capital_gains_amount"
            ),
            value=1_000.0,
        ),
        _soi_capital_gains_fact(
            2022,
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.us.all.net_capital_gains_returns"
            ),
            measure_id="net_capital_gains_returns",
            value=100.0,
        ),
        _soi_capital_gains_fact(
            2022,
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.state_broad.ca.all."
                "net_capital_gains_amount"
            ),
            geography_level="state",
            geography_id="0400000US06",
            value=250.0,
        ),
        _soi_capital_gains_fact(
            2022,
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.state_broad.ny.all."
                "net_capital_gains_amount"
            ),
            geography_level="state",
            geography_id="0400000US36",
            value=150.0,
        ),
        _soi_capital_gains_fact(
            2022,
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.state_broad.ca.all."
                "net_capital_gains_returns"
            ),
            measure_id="net_capital_gains_returns",
            geography_level="state",
            geography_id="0400000US06",
            value=25.0,
        ),
        _soi_capital_gains_fact(
            2023,
            source_record_id="irs_soi.ty2023.table_1_4.all.net_capital_gains_amount",
            layout_record_set_id="irs_soi.ty2023.table_1_4",
            value=800.0,
        ),
        _with_feed_universe(
            _soi_capital_gains_fact(
                2023,
                source_record_id=(
                    "irs_soi.ty2023.itemized_all_returns.all.net_capital_gains_amount"
                ),
                layout_record_set_id="irs_soi.ty2023.itemized_all_returns",
                value=600.0,
            )
        ),
        _soi_capital_gains_fact(
            2023,
            source_record_id="irs_soi.ty2023.table_1_4.all.net_capital_gains_returns",
            measure_id="net_capital_gains_returns",
            layout_record_set_id="irs_soi.ty2023.table_1_4",
            value=40.0,
        ),
    ]

    registry = compile_us_fiscal_target_registry(
        facts, allow_unaged_dollar_targets=True
    )

    specs = {spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs}
    assert (
        "irs_soi.ty2022.historic_table_2.us.all.net_capital_gains_amount" not in specs
    )
    assert (
        "irs_soi.ty2022.historic_table_2.us.all.net_capital_gains_returns" not in specs
    )
    ca_amount = specs[
        "irs_soi.ty2022.historic_table_2.state_broad.ca.all.net_capital_gains_amount"
    ]
    ny_amount = specs[
        "irs_soi.ty2022.historic_table_2.state_broad.ny.all.net_capital_gains_amount"
    ]
    ca_returns = specs[
        "irs_soi.ty2022.historic_table_2.state_broad.ca.all.net_capital_gains_returns"
    ]
    assert ca_amount.value == 200.0
    assert ny_amount.value == 120.0
    assert ca_returns.value == 10.0
    assert ca_amount.metadata["uprating_index"] == (
        "national_control_net_capital_gains_amount"
    )
    assert ca_amount.metadata["uprating_factor"] == "0.8"
    assert (
        ca_amount.metadata["uprating_index_source_record_id"]
        == "irs_soi.ty2023.table_1_4.all.net_capital_gains_amount"
    )
    assert ca_amount.metadata["stale_distribution_rebased_to_active_total"] == "true"
    # The rebase lands the value at the CONTROL's period (TY2023), never the
    # build period — target aging owns the remaining links (the Build N
    # cross-vintage defect: states stopped at TY2023 while the national row
    # continued to TY2024).
    assert ca_amount.metadata["uprating_to_period"] == "2023"
    assert ca_returns.metadata["uprating_index"] == (
        "national_control_net_capital_gains_returns"
    )
    assert ca_returns.metadata["uprating_factor"] == "0.4"


def test_rebased_capital_gains_rows_age_the_remaining_links_to_build() -> None:
    # The chain-completion law: a row uprated to a TY2023 control receives
    # exactly the control->build CBO net-capital-gain factor, so the state
    # family and the TY2023-sourced national row project the same 2024
    # quantity (microcosm#462 cross-vintage adjudication).
    from microcosm.build.us_runtime.target_aging import age_us_dollar_targets
    from microcosm.calibrate import TargetRegistry, TargetSpec

    rebased = TargetSpec(
        name="state_cg_slice",
        entity="household",
        measure="state_cg_slice",
        value=100_000_000_000.0,
        period=2024,
        source="irs_soi",
        family="irs_soi",
        metadata={
            "measure_mode": "sum",
            "source_period": "2022",
            "source_measure_id": "net_capital_gains_amount",
            "ledger_source_record_id": "state_cg_slice",
            "uprating_factor": "0.7719",
            "uprating_from_period": "2022",
            "uprating_to_period": "2023",
        },
    )
    registry = TargetRegistry([rebased], country="us")
    facts = (
        _cbo_income_source_projection_fact(
            2023, "net_capital_gain", value=981_400_000_000
        ),
        _cbo_income_source_projection_fact(
            2024, "net_capital_gain", value=1_290_900_000_000
        ),
    )

    aged = age_us_dollar_targets(registry, facts, target_period=2024)
    spec = aged.specs[0]
    expected_factor = 1_290_900_000_000 / 981_400_000_000
    assert abs(spec.value - 100_000_000_000.0 * expected_factor) < 1e-3
    assert spec.metadata["basis"] == "projection"
    assert abs(float(spec.metadata["aging_factor"]) - expected_factor) < 1e-12
    # Aged from the CONTROL period, not the original source period — the
    # rebase covered 2022->2023, aging covers 2023->2024, nothing twice.
    assert spec.metadata["source_period"] == "2023"


def test_uprated_row_with_unparseable_effective_period_fails_closed() -> None:
    # microcosm-authored uprating stamps must parse; a malformed one must
    # never fail open into a silent factor-one pass (PR #488 finding 1).
    from microcosm.build.us_runtime.target_aging import age_us_dollar_targets
    from microcosm.calibrate import TargetRegistry, TargetSpec

    malformed = TargetSpec(
        name="bad_stamp",
        entity="household",
        measure="bad_stamp",
        value=1_000.0,
        period=2024,
        source="irs_soi",
        family="irs_soi",
        metadata={
            "measure_mode": "sum",
            "source_period": "2022",
            "source_measure_id": "net_capital_gains_amount",
            "ledger_source_record_id": "bad_stamp",
            "uprating_factor": "1.1",
            "uprating_from_period": "2022",
            "uprating_to_period": "banana",
        },
    )
    registry = TargetRegistry([malformed], country="us")
    facts = (
        _cbo_income_source_projection_fact(
            2023, "net_capital_gain", value=981_400_000_000
        ),
        _cbo_income_source_projection_fact(
            2024, "net_capital_gain", value=1_290_900_000_000
        ),
    )
    try:
        age_us_dollar_targets(registry, facts, target_period=2024)
    except ValueError as exc:
        assert "unparseable" in str(exc)
    else:
        raise AssertionError("malformed uprating_to_period must fail closed")

    # The guard covers count rows too — they never age, but their stamps
    # must still parse (round-2 finding 1).
    malformed_count = TargetSpec(
        name="bad_stamp_count",
        entity="household",
        measure="bad_stamp_count",
        value=1_000.0,
        period=2024,
        source="irs_soi",
        family="irs_soi",
        metadata={
            "measure_mode": "indicator_sum",
            "source_period": "2022",
            "source_measure_id": "net_capital_gains_returns",
            "ledger_source_record_id": "bad_stamp_count",
            "uprating_factor": "1.1",
            "uprating_from_period": "2022",
            "uprating_to_period": "banana",
        },
    )
    try:
        age_us_dollar_targets(
            TargetRegistry([malformed_count], country="us"),
            facts,
            target_period=2024,
        )
    except ValueError as exc:
        assert "unparseable" in str(exc)
    else:
        raise AssertionError("count rows with malformed stamps must fail closed")


def test_rebased_interest_rows_age_the_remaining_links_to_build() -> None:
    # The taxable-interest pass shares the chain-completion law: a row
    # rebased to a TY2023 control receives the remaining CBO AGI link
    # (PR #488 finding 2 — 467 real-feed specs were mask-stamped to 2024).
    from microcosm.build.us_runtime.target_aging import age_us_dollar_targets
    from microcosm.calibrate import TargetRegistry, TargetSpec

    rebased = TargetSpec(
        name="state_interest_slice",
        entity="household",
        measure="state_interest_slice",
        value=10_000_000_000.0,
        period=2024,
        source="irs_soi",
        family="irs_soi",
        metadata={
            "measure_mode": "sum",
            "source_period": "2022",
            "source_measure_id": "taxable_interest_amount",
            "ledger_source_record_id": "state_interest_slice",
            "uprating_factor": "1.05",
            "uprating_from_period": "2022",
            "uprating_to_period": "2023",
        },
    )
    registry = TargetRegistry([rebased], country="us")
    facts = (
        _cbo_income_source_projection_fact(
            2023, "adjusted_gross_income", value=15_000_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2024, "adjusted_gross_income", value=16_500_000_000_000
        ),
    )
    aged = age_us_dollar_targets(registry, facts, target_period=2024)
    spec = aged.specs[0]
    assert abs(spec.value - 10_000_000_000.0 * 1.1) < 1e-3
    assert spec.metadata["source_period"] == "2023"


def test_stale_soi_capital_gains_rebases_when_source_national_row_is_not_kept() -> None:
    facts = [
        *packaged_reference_facts(),
        _soi_capital_gains_fact(
            2022,
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.us.all.net_capital_gains_amount"
            ),
            value=1_000.0,
        ),
        _soi_capital_gains_fact(
            2022,
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.state_broad.ca.all."
                "net_capital_gains_amount"
            ),
            geography_level="state",
            geography_id="0400000US06",
            value=250.0,
        ),
        _soi_capital_gains_fact(
            2023,
            source_record_id="irs_soi.ty2023.table_1_4.all.net_capital_gains_amount",
            layout_record_set_id="irs_soi.ty2023.table_1_4",
            value=800.0,
        ),
        _soi_capital_gains_fact(
            2024,
            source_record_id="irs_soi.ty2024.table_1_4.all.net_capital_gains_amount",
            layout_record_set_id="irs_soi.ty2024.table_1_4",
            value=900.0,
        ),
    ]

    registry = compile_us_fiscal_target_registry(
        facts, allow_unaged_dollar_targets=True
    )

    specs = {spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs}
    assert (
        "irs_soi.ty2022.historic_table_2.us.all.net_capital_gains_amount" not in specs
    )
    ca_amount = specs[
        "irs_soi.ty2022.historic_table_2.state_broad.ca.all.net_capital_gains_amount"
    ]
    assert ca_amount.value == 225.0
    assert ca_amount.metadata["uprating_factor"] == "0.9"
    assert (
        ca_amount.metadata["uprating_index_source_record_id"]
        == "irs_soi.ty2024.table_1_4.all.net_capital_gains_amount"
    )


def test_stale_soi_capital_gains_without_source_total_is_refused() -> None:
    """A newer control binds beside the state rows, and the US total of their
    own file is not there: the rows cannot take a share of it, and at their
    own level they would bind the line-7 concept beside the control. The
    compile refuses, as for every pair of the national pass."""
    state_record_id = (
        "irs_soi.ty2022.historic_table_2.state_broad.ca.all.net_capital_gains_amount"
    )
    facts = [
        *packaged_reference_facts(),
        _soi_capital_gains_fact(
            2022,
            source_record_id=state_record_id,
            geography_level="state",
            geography_id="0400000US06",
            value=250.0,
        ),
        _soi_capital_gains_fact(
            2024,
            source_record_id="irs_soi.ty2024.table_1_4.all.net_capital_gains_amount",
            layout_record_set_id="irs_soi.ty2024.table_1_4",
            value=900.0,
        ),
    ]

    assert state_record_id
    with pytest.raises(ValueError, match="holds no US total of their file"):
        compile_us_fiscal_target_registry(facts, allow_unaged_dollar_targets=True)


_CG_T14_RETURNS = "irs_soi.ty2023.table_1_4.all.net_capital_gains_returns"
_CG_T14_AMOUNT = "irs_soi.ty2023.table_1_4.all.net_capital_gains_amount"
_CG_CD_RECORD_SET = "irs_soi.ty2023.congressional_district_2022.all_returns"
_CG_HT2_CA_RETURNS = (
    "irs_soi.ty2022.historic_table_2.state_broad.ca.all.net_capital_gains_returns"
)
_CG_HT2_CA_AMOUNT = (
    "irs_soi.ty2022.historic_table_2.state_broad.ca.all.net_capital_gains_amount"
)


def _capital_gains_ht2_facts() -> list[dict[str, object]]:
    """TY2022 Historic Table 2 line-7 rows: US 100 / 1,000 and CA 25 / 250."""
    return [
        _soi_capital_gains_fact(
            2022,
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.us.all.net_capital_gains_returns"
            ),
            measure_id="net_capital_gains_returns",
            value=100.0,
        ),
        _soi_capital_gains_fact(
            2022,
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.us.all.net_capital_gains_amount"
            ),
            value=1_000.0,
        ),
        _soi_capital_gains_fact(
            2022,
            source_record_id=_CG_HT2_CA_RETURNS,
            measure_id="net_capital_gains_returns",
            geography_level="state",
            geography_id="0400000US06",
            value=25.0,
        ),
        _soi_capital_gains_fact(
            2022,
            source_record_id=_CG_HT2_CA_AMOUNT,
            geography_level="state",
            geography_id="0400000US06",
            value=250.0,
        ),
    ]


def _capital_gains_cd_us_facts() -> list[dict[str, object]]:
    """The congressional-district file's US row: TY2022 line-7 data stamped
    ty2023, as on the pinned feed (PolicyEngine/chronicle#117)."""
    return [
        _soi_capital_gains_fact(
            2023,
            source_record_id=f"{_CG_CD_RECORD_SET}.us.net_capital_gains_returns",
            measure_id="net_capital_gains_returns",
            layout_record_set_id=_CG_CD_RECORD_SET,
            value=98.0,
        ),
        _soi_capital_gains_fact(
            2023,
            source_record_id=f"{_CG_CD_RECORD_SET}.us.net_capital_gains_amount",
            layout_record_set_id=_CG_CD_RECORD_SET,
            value=925.0,
        ),
    ]


def _capital_gains_t14_facts() -> list[dict[str, object]]:
    """Table 1.4 ty2023 Schedule D taxable net gain: 40 returns / 800."""
    return [
        _soi_capital_gains_fact(
            2023,
            source_record_id=_CG_T14_RETURNS,
            measure_id="net_capital_gains_returns",
            layout_record_set_id="irs_soi.ty2023.table_1_4",
            value=40.0,
        ),
        _soi_capital_gains_fact(
            2023,
            source_record_id=_CG_T14_AMOUNT,
            layout_record_set_id="irs_soi.ty2023.table_1_4",
            value=800.0,
        ),
    ]


@pytest.mark.parametrize("cd_first", [True, False], ids=["cd-first", "t14-first"])
def test_capital_gains_controls_are_table_1_4_in_either_feed_order(
    cd_first: bool,
) -> None:
    """A congressional-district US row that shares Table 1.4's period never
    becomes the control, whichever comes first in the feed (microcosm#1035).
    On the pinned feed it sorted first and set the HT2 state returns rows at
    2.39x the national Table 1.4 target of the same model quantity. The
    control of the pair is read from Table 1.4 only, and the district file's
    US row, a national row of the line-7 concept, stops binding beside it."""
    cd, t14 = _capital_gains_cd_us_facts(), _capital_gains_t14_facts()
    facts = [
        *packaged_reference_facts(),
        *_capital_gains_ht2_facts(),
        *(cd + t14 if cd_first else t14 + cd),
    ]

    registry = compile_us_fiscal_target_registry(
        facts, allow_unaged_dollar_targets=True
    )
    specs = {spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs}
    ca_returns = specs[_CG_HT2_CA_RETURNS]
    ca_amount = specs[_CG_HT2_CA_AMOUNT]
    assert ca_returns.value == 10.0
    assert ca_returns.metadata["uprating_factor"] == "0.4"
    assert ca_returns.metadata["uprating_index_source_record_id"] == _CG_T14_RETURNS
    assert ca_amount.value == 200.0
    assert ca_amount.metadata["uprating_index_source_record_id"] == _CG_T14_AMOUNT
    for spec in (ca_returns, ca_amount):
        # The bridge is declared: the row supplies a line-7 share, the level
        # comes from the Schedule D concept capital_gains_gross measures.
        assert spec.metadata["ledger_source_concept"].startswith("irs_soi.")
        assert (
            "form_1040_capital_gain_or_loss" in spec.metadata["ledger_source_concept"]
        )
        control = specs[spec.metadata[PARENT_KEY]]
        assert "taxable_net_capital_gains" in control.metadata["ledger_source_concept"]
    assert not [name for name in specs if name.startswith(f"{_CG_CD_RECORD_SET}.us.")]


def test_capital_gains_rows_without_a_concept_matched_control_are_dropped() -> None:
    """With only a congressional-district row stamped later, no control
    exists, and a line-7 row cannot stand as a capital_gains_gross level: no
    row of the line-7 concept binds, the district file's US row included."""
    facts = [
        *packaged_reference_facts(),
        *_capital_gains_ht2_facts(),
        *_capital_gains_cd_us_facts(),
    ]

    registry = compile_us_fiscal_target_registry(
        facts, allow_unaged_dollar_targets=True
    )
    source_record_ids = {
        spec.metadata["ledger_source_record_id"] for spec in registry.specs
    }
    assert _CG_HT2_CA_RETURNS not in source_record_ids
    assert _CG_HT2_CA_AMOUNT not in source_record_ids
    assert not [
        name
        for name in source_record_ids
        if name.startswith(f"{_CG_CD_RECORD_SET}.us.")
    ]


def test_capital_gains_rows_whose_control_predates_them_are_dropped() -> None:
    """A control older than the HT2 row would reverse its period, so the row
    drops rather than ship its line-7 level."""
    facts = [
        *packaged_reference_facts(),
        *_capital_gains_ht2_facts(),
        _soi_capital_gains_fact(
            2021,
            source_record_id="irs_soi.ty2021.table_1_4.all.net_capital_gains_returns",
            measure_id="net_capital_gains_returns",
            layout_record_set_id="irs_soi.ty2021.table_1_4",
            value=41.0,
        ),
    ]

    registry = compile_us_fiscal_target_registry(
        facts, allow_unaged_dollar_targets=True
    )
    source_record_ids = {
        spec.metadata["ledger_source_record_id"] for spec in registry.specs
    }
    assert _CG_HT2_CA_RETURNS not in source_record_ids


@pytest.mark.parametrize(
    ("record_set_id", "family"),
    [
        ("irs_soi.ty2023.table_1_4", "table_1_4"),
        ("irs_soi.table_1_4", "table_1_4"),
        ("irs_soi.ty2022.historic_table_2.us", "historic_table_2"),
        ("irs_soi.ty2022.historic_table_2.state_broad", "historic_table_2"),
        (_CG_CD_RECORD_SET, "congressional_district"),
        (
            "irs_soi.ty2024.congressional_district_2024.all_returns",
            "congressional_district",
        ),
        ("irs_soi.congressional_district_2022.all_returns", "congressional_district"),
        ("irs_soi.ty2023.table_4_3.all_returns_excluding_dependents", "table_4_3"),
        ("irs_soi.ty2023", ""),
        ("cbo.revenue_projection.ty2023", ""),
        ("", ""),
    ],
)
def test_soi_record_set_family_drops_period_and_data_vintage(
    record_set_id: str, family: str
) -> None:
    assert fiscal_targets._soi_record_set_family(record_set_id) == family


def test_rebased_capital_gains_states_never_outgrow_their_control() -> None:
    """Property: whatever the HT2 state rows and national total, rebased
    state rows keep their HT2 shares and so sum to the control times the
    states' share of the HT2 nation; when the HT2 states sum to at most the
    HT2 nation, they sum to at most the control."""
    pytest.importorskip("hypothesis")
    from hypothesis import given, settings
    from hypothesis import strategies as st

    states = (("ca", "06"), ("ny", "36"), ("tx", "48"))

    @settings(max_examples=25, deadline=None)
    @given(
        st.lists(
            st.integers(min_value=1, max_value=10_000_000),
            min_size=len(states),
            max_size=len(states),
        ),
        st.integers(min_value=0, max_value=5_000_000),
        st.integers(min_value=1, max_value=50_000_000),
    )
    def check(state_values, other_areas, control_value) -> None:
        national = sum(state_values) + other_areas
        facts = [
            *packaged_reference_facts(),
            _soi_capital_gains_fact(
                2022,
                source_record_id=(
                    "irs_soi.ty2022.historic_table_2.us.all.net_capital_gains_returns"
                ),
                measure_id="net_capital_gains_returns",
                value=float(national),
            ),
            *(
                _soi_capital_gains_fact(
                    2022,
                    source_record_id=(
                        "irs_soi.ty2022.historic_table_2.state_broad."
                        f"{postal}.all.net_capital_gains_returns"
                    ),
                    measure_id="net_capital_gains_returns",
                    geography_level="state",
                    geography_id=f"0400000US{fips}",
                    value=float(value),
                )
                for (postal, fips), value in zip(states, state_values, strict=True)
            ),
            _soi_capital_gains_fact(
                2023,
                source_record_id=_CG_T14_RETURNS,
                measure_id="net_capital_gains_returns",
                layout_record_set_id="irs_soi.ty2023.table_1_4",
                value=float(control_value),
            ),
        ]
        registry = compile_us_fiscal_target_registry(
            facts, allow_unaged_dollar_targets=True
        )
        rebased = [
            spec
            for spec in registry.specs
            if ".historic_table_2.state_broad." in spec.name
            and spec.metadata.get("source_measure_id") == "net_capital_gains_returns"
        ]
        assert len(rebased) == len(states)
        total = sum(spec.value for spec in rebased)
        assert math.isclose(
            total, control_value * sum(state_values) / national, rel_tol=1e-12
        )
        assert total <= control_value * (1 + 1e-12)

    check()


def _capital_gains_cd_package_facts(
    *,
    us: tuple[float, float] = (98.0, 925.0),
    hawaii: tuple[float, float] = (4.0, 40.0),
    districts: tuple[tuple[float, float], ...] = ((1.5, 10.0), (2.5, 30.0)),
) -> list[dict[str, object]]:
    """A congressional-district package's line-7 rows, stamped ty2023 like the
    pinned feed: the US row, Hawaii, and Hawaii's two districts, each as
    (returns, amount)."""
    facts = []
    for index, measure in enumerate(
        ("net_capital_gains_returns", "net_capital_gains_amount")
    ):
        facts.append(
            _soi_congressional_district_fact(
                measure,
                us[index],
                groupby_value_id="us",
                geography_level="country",
                geography_id="0100000US",
            )
        )
        facts.append(
            _soi_congressional_district_fact(
                measure,
                hawaii[index],
                groupby_value_id="hi_total",
                geography_level="state",
                geography_id="0400000US15",
            )
        )
        for number, values in enumerate(districts, start=1):
            facts.append(
                _soi_congressional_district_fact(
                    measure,
                    values[index],
                    groupby_value_id=f"hi_0{number}",
                    geography_id=f"5001700US150{number}",
                )
            )
    return facts


def _congressional_district_capital_gains_specs(registry) -> dict[str, object]:
    return {
        spec.name: spec
        for spec in registry.specs
        if spec.metadata.get("source_measure_id")
        in {"net_capital_gains_returns", "net_capital_gains_amount"}
        and ".congressional_district_" in spec.metadata["ledger_layout_record_set_id"]
    }


_CG_HT2_HI_RETURNS = (
    "irs_soi.ty2022.historic_table_2.state_broad.hi.all.net_capital_gains_returns"
)
_CG_HT2_HI_AMOUNT = (
    "irs_soi.ty2022.historic_table_2.state_broad.hi.all.net_capital_gains_amount"
)


def _capital_gains_ht2_hawaii_facts() -> list[dict[str, object]]:
    """TY2022 Historic Table 2 line-7 rows of Hawaii: 8 / 80, beside the US
    100 / 1,000 of ``_capital_gains_ht2_facts``."""
    return [
        _soi_capital_gains_fact(
            2022,
            source_record_id=source_record_id,
            measure_id=measure,
            geography_level="state",
            geography_id="0400000US15",
            layout_record_set_id="irs_soi.ty2022.historic_table_2.state_broad.hi",
            value=value,
        )
        for source_record_id, measure, value in (
            (_CG_HT2_HI_RETURNS, "net_capital_gains_returns", 8.0),
            (_CG_HT2_HI_AMOUNT, "net_capital_gains_amount", 80.0),
        )
    ]


def _capital_gains_hawaii_districts(registry, measure: str) -> list:
    """The district capital-gains targets of one measure, by district."""
    return sorted(
        (
            spec
            for spec in _congressional_district_capital_gains_specs(registry).values()
            if spec.metadata["source_measure_id"] == measure
        ),
        key=lambda spec: spec.metadata["ledger_geography_id"],
    )


@pytest.mark.parametrize(
    "file_us_row", [True, False], ids=["file-us-row", "no-file-us-row"]
)
def test_congressional_district_capital_gains_rows_nest_in_the_rebased_state_row(
    file_us_row: bool,
) -> None:
    """The congressional-district file's N01000/A01000 count Form 1040 line 7,
    like Historic Table 2. Row 1 gives each Historic Table 2 state row its
    share of the HT2 US row times the Table 1.4 level (microcosm#1038), and
    the district rows nest in their state row (microcosm#1760): each takes
    its share of the state's district rows times the state row, and the state
    row's period keys, so it ages as the state row does. The file's own US
    and state rows never ship and divide nothing: the district values are
    the same with the file's US row or without it (Chronicle removed it,
    PolicyEngine/chronicle#451). On the c5e5bf8 feed the district rows
    shipped as line-7 levels, and the file's US returns row was 2.41x the
    Table 1.4 target of the same model quantity on the full surface."""
    facts = [
        *packaged_reference_facts(),
        *_capital_gains_ht2_facts(),
        *_capital_gains_ht2_hawaii_facts(),
        *(
            fact
            for fact in _capital_gains_cd_package_at(2022)
            if file_us_row or fact["layout"]["groupby_value_id"] != "us"
        ),
        *_capital_gains_t14_facts(),
    ]

    registry = compile_us_fiscal_target_registry(
        facts,
        congressional_district_vintage_crosswalk=_HI_CROSSWALK,
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs}
    assert {
        spec.metadata["ledger_geography_level"]
        for spec in _congressional_district_capital_gains_specs(registry).values()
    } == {"congressional_district"}
    for measure, state_id, control_id, state_value, districts in (
        (
            "net_capital_gains_returns",
            _CG_HT2_HI_RETURNS,
            _CG_T14_RETURNS,
            8.0 / 100.0 * 40.0,
            (1.5, 2.5),
        ),
        (
            "net_capital_gains_amount",
            _CG_HT2_HI_AMOUNT,
            _CG_T14_AMOUNT,
            80.0 / 1_000.0 * 800.0,
            (10.0, 30.0),
        ),
    ):
        state = specs[state_id]
        assert math.isclose(state.value, state_value, rel_tol=1e-12)
        children = _capital_gains_hawaii_districts(registry, measure)
        assert len(children) == len(districts)
        for child, raw in zip(children, districts, strict=True):
            assert math.isclose(
                child.value, raw / math.fsum(districts) * state_value, rel_tol=1e-12
            )
            assert child.metadata["cross_grain_parent"] == state.name
            assert child.metadata["uprating_index_source_record_id"] == control_id
            assert child.metadata["uprating_to_period"] == "2023"
            assert state.metadata["uprating_to_period"] == "2023"
            assert child.metadata["uprating_from_period"] == "2022"
            assert not [key for key in child.metadata if key.startswith("hierarchy_")]

    # Historic Table 2 rows keep dividing by the HT2 US row (100 / 1,000).
    assert specs[_CG_HT2_CA_RETURNS].value == 10.0
    assert specs[_CG_HT2_CA_AMOUNT].value == 200.0


#: The pinned feed's 22incd.csv: TY2022 data that Chronicle stamped ty2023
#: before the re-pin to 13294b93 (PolicyEngine/chronicle#117). A
#: source-vintage correction keys on these.
_CD_2022_SOURCE_SHA256 = (
    "137522878af78d624cfddc0e17cd36ae76a21b7bed166c7bb96ad3243a18a668"
)


def _capital_gains_cd_package_at(stamp: int) -> list[dict[str, object]]:
    """The congressional-district capital-gains rows of
    ``_capital_gains_cd_package_facts``, stamped ``stamp``, carrying the
    pinned 22incd.csv's digest and raw key."""
    record_set_id = f"irs_soi.ty{stamp}.congressional_district_2022.all_returns"
    facts = []
    for fact in _capital_gains_cd_package_facts():
        row = fact["layout"]["groupby_value_id"]
        measure = fact["layout"]["measure_id"]
        restamped = _dynamic_ledger_fact(
            source_record_id=f"{record_set_id}.{row}.{measure}",
            source_name="irs_soi",
            measure_id=measure,
            value=fact["value"],
            period_value=stamp,
            geography_level=fact["geography"]["level"],
            geography_id=fact["geography"]["id"],
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id=record_set_id,
            groupby_dimension="irs_soi.congressional_district",
            groupby_value_id=row,
        )
        restamped["source"].update(
            {
                "source_file": "22incd.csv",
                "source_sha256": _CD_2022_SOURCE_SHA256,
                "raw_r2_key": (
                    "raw/irs_soi/soi-congressional-district-2022/2022/"
                    f"{_CD_2022_SOURCE_SHA256}/22incd.csv"
                ),
                "vintage": f"tax_year_{stamp}",
            }
        )
        facts.append(restamped)
    return facts


def test_congressional_district_capital_gains_take_their_state_rows_period(
    reviewed_restamps,
) -> None:
    """A district row holds a share of its state row's value, so it takes the
    state row's period (microcosm#1760). The TY2022 district package nests in
    the TY2022 Historic Table 2 row of its state, which row 1 put at the
    Table 1.4 level of 2023; aged to 2024, its amounts take the state row's
    CBO net-capital-gain factor from 2023, not from 2022. The same package
    stamped ty2023, as on the c5e5bf8 feed, is refused at compile, even with
    that feed's restamp register in force: its rows would hold a share of a
    2022 value at 2023 (microcosm#1030, microcosm#1038)."""
    cbo = [
        _cbo_income_source_projection_fact(2023, "net_capital_gain", value=981.4e9),
        _cbo_income_source_projection_fact(2024, "net_capital_gain", value=1290.9e9),
    ]

    def compiled(stamp: int):
        return compile_us_fiscal_target_registry(
            [
                *packaged_reference_facts(),
                *_capital_gains_ht2_facts(),
                *_capital_gains_ht2_hawaii_facts(),
                *_capital_gains_cd_package_at(stamp),
                *_capital_gains_t14_facts(),
                *cbo,
            ],
            target_period=2024,
            congressional_district_vintage_crosswalk=_HI_CROSSWALK,
            age_targets=True,
            allow_unaged_dollar_targets=True,
        )

    with pytest.raises(ValueError, match="a child holds a share of its parent's"):
        compiled(2023)
    registry = compiled(2022)

    ratio = 1290.9e9 / 981.4e9
    state = next(
        spec
        for spec in registry.specs
        if spec.metadata["ledger_source_record_id"] == _CG_HT2_HI_AMOUNT
    )
    assert math.isclose(float(state.metadata["aging_factor"]), ratio, rel_tol=1e-12)
    districts = _capital_gains_hawaii_districts(registry, "net_capital_gains_amount")
    for spec, share in zip(districts, (10.0 / 40.0, 30.0 / 40.0), strict=True):
        assert spec.metadata["uprating_to_period"] == "2023"
        assert spec.metadata["aging_factor"] == state.metadata["aging_factor"]
        assert math.isclose(
            spec.value, share * 80.0 / 1_000.0 * 800.0 * ratio, rel_tol=1e-12
        )
    assert math.isclose(
        math.fsum(spec.value for spec in districts), state.value, rel_tol=1e-12
    )


def test_congressional_district_capital_gains_rows_without_a_control_are_dropped() -> (
    None
):
    """Without a Schedule D control no congressional-district capital-gains row
    compiles: the file's line-7 counts are never a capital_gains_gross level."""
    facts = [*packaged_reference_facts(), *_capital_gains_cd_package_facts()]

    registry = compile_us_fiscal_target_registry(
        facts, allow_unaged_dollar_targets=True
    )

    assert _congressional_district_capital_gains_specs(registry) == {}


@pytest.mark.parametrize(
    "key",
    [
        fiscal_targets._dynamic_target_key,
        congressional_district_vintage._proxy_shape_key,
        lambda fact: congressional_district_vintage._translated_quantity_key(
            fact, target_geography_id="5001900US1501"
        ),
    ],
    ids=["latest-vintage selection", "fill of a one-seat state", "crosswalk"],
)
@pytest.mark.parametrize("unrestricted", ["all", "All", " ALL ", "", None])
def test_each_step_reads_a_dimension_that_restricts_nothing_as_no_dimension(
    key, unrestricted
) -> None:
    """Each step of the compile that compares two facts as one quantity
    compares them as the cell rule does: a dimension that restricts nothing
    is no dimension, and a dimension that restricts is one. A step that
    compared the dimensions as written would split a quantity that the next
    step joins, and a part of it would drop (review of microcosm#1791)."""

    stated = _soi_congressional_district_fact(
        "net_capital_gains_returns",
        2.0,
        groupby_value_id="hi_01",
        geography_id="5001700US1501",
    )
    bare = {**stated, "dimensions": {"filing_status": "all"}}

    def with_income_range(value):
        return {**bare, "dimensions": {**bare["dimensions"], "income_range": value}}

    assert key(with_income_range(unrestricted)) == key(bare)
    assert key(with_income_range("under_25k")) != key(bare)


def test_congressional_district_capital_gains_shares_conserve_the_control() -> None:
    """Property: whatever the Historic Table 2 rows, the district package, the
    Table 1.4 level and the feed order, no capital-gains row of the district
    file ships at the country or the state level. Each Historic Table 2
    state row is its share of the HT2 US row times the control, so the
    states sum to the control times their share of the US row, never past
    it. Each district row is its share of its state's district rows times
    its state row, so the districts of a state add up to it (microcosm#1760).
    The file's own state and US rows divide nothing, whatever their values.
    A state that is at-large on the source plan keeps no district row,
    whether the file gives its seat a row or only a state total, from which
    the crosswalk fills the seat. The order is part of the draw, so the
    result is order-free."""
    pytest.importorskip("hypothesis")
    from hypothesis import given, settings
    from hypothesis import strategies as st

    # Two-district states and one single-district state. The e24e290e file
    # gives a single-district state a seat row (vt_00) and no state total;
    # the c5e5bf8 file gave it the state total only.
    two_district_states = (("hi", "15"), ("id", "16"), ("me", "23"))
    at_large = ("vt", "50")
    measure = "net_capital_gains_returns"
    record_set = "irs_soi.ty2022.congressional_district_2022.all_returns"
    crosswalk = [
        *(
            {
                "source_geography_id": f"5001700US{fips}0{number}",
                "target_geography_id": f"5001900US{fips}0{number}",
                "weight": 1.0,
            }
            for _postal, fips in two_district_states
            for number in (1, 2)
        ),
        {
            "source_geography_id": f"5001700US{at_large[1]}00",
            "target_geography_id": f"5001900US{at_large[1]}00",
            "weight": 1.0,
        },
    ]
    values = st.integers(min_value=1, max_value=10_000_000)

    def file_row(row: str, value: float, level: str, geography_id: str):
        return _dynamic_ledger_fact(
            source_record_id=f"{record_set}.{row}.{measure}",
            source_name="irs_soi",
            measure_id=measure,
            value=float(value),
            period_value=2022,
            geography_level=level,
            geography_id=geography_id,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id=record_set,
            groupby_dimension="irs_soi.congressional_district",
            groupby_value_id=row,
        )

    def ht2_state_id(postal: str) -> str:
        return f"irs_soi.ty2022.historic_table_2.state_broad.{postal}.all.{measure}"

    @settings(max_examples=25, deadline=None)
    @given(
        districts=st.lists(
            st.tuples(values, values),
            min_size=len(two_district_states),
            max_size=len(two_district_states),
        ),
        # Each Historic Table 2 state row is within 5% of its districts' sum,
        # so no state's factor leaves the band around the median and every
        # district row binds.
        gaps=st.lists(
            st.floats(min_value=0.95, max_value=1.05),
            min_size=len(two_district_states),
            max_size=len(two_district_states),
        ),
        file_excess=st.lists(
            st.integers(min_value=0, max_value=1_000_000),
            min_size=len(two_district_states),
            max_size=len(two_district_states),
        ),
        at_large_value=values,
        at_large_row=st.sampled_from(("seat", "state")),
        ht2_rest=values,
        file_rest=st.integers(min_value=0, max_value=50_000_000),
        control=values,
        order=st.randoms(use_true_random=False),
    )
    def check(
        districts,
        gaps,
        file_excess,
        at_large_value,
        at_large_row,
        ht2_rest,
        file_rest,
        control,
        order,
    ):
        ht2_states: dict[str, float] = {}
        file_states: dict[str, float] = {}
        facts = []
        for (postal, fips), pair, gap, excess in zip(
            two_district_states, districts, gaps, file_excess, strict=True
        ):
            ht2_states[postal] = sum(pair) * gap
            file_states[postal] = float(sum(pair) + excess)
            facts.append(
                file_row(
                    f"{postal}_total",
                    file_states[postal],
                    "state",
                    f"0400000US{fips}",
                )
            )
            for number, value in enumerate(pair, start=1):
                facts.append(
                    file_row(
                        f"{postal}_0{number}",
                        value,
                        "congressional_district",
                        f"5001700US{fips}0{number}",
                    )
                )
        ht2_states[at_large[0]] = float(at_large_value)
        file_states[at_large[0]] = float(at_large_value)
        facts.append(
            file_row(
                f"{at_large[0]}_00",
                at_large_value,
                "congressional_district",
                f"5001700US{at_large[1]}00",
            )
            if at_large_row == "seat"
            else file_row(
                f"{at_large[0]}_total",
                at_large_value,
                "state",
                f"0400000US{at_large[1]}",
            )
        )
        facts.append(
            file_row(
                "us", sum(file_states.values()) + file_rest, "country", "0100000US"
            )
        )
        ht2_us = sum(ht2_states.values()) + ht2_rest
        fips_of = dict((*two_district_states, at_large))
        facts += [
            _soi_capital_gains_fact(
                2022,
                source_record_id=ht2_state_id(postal),
                measure_id=measure,
                geography_level="state",
                geography_id=f"0400000US{fips_of[postal]}",
                layout_record_set_id=(
                    f"irs_soi.ty2022.historic_table_2.state_broad.{postal}"
                ),
                value=value,
            )
            for postal, value in ht2_states.items()
        ]
        facts.append(
            _soi_capital_gains_fact(
                2022,
                source_record_id=(f"irs_soi.ty2022.historic_table_2.us.all.{measure}"),
                measure_id=measure,
                value=ht2_us,
            )
        )
        facts.append(
            _soi_capital_gains_fact(
                2023,
                source_record_id=_CG_T14_RETURNS,
                measure_id=measure,
                layout_record_set_id="irs_soi.ty2023.table_1_4",
                value=float(control),
            )
        )
        order.shuffle(facts)
        registry = compile_us_fiscal_target_registry(
            [*packaged_reference_facts(), *facts],
            congressional_district_vintage_crosswalk=crosswalk,
            allow_unaged_dollar_targets=True,
        )

        specs = {spec.name: spec for spec in registry.specs}
        state_rows = {
            postal: next(
                spec
                for spec in registry.specs
                if spec.metadata["ledger_source_record_id"] == ht2_state_id(postal)
            )
            for postal in ht2_states
        }
        for postal, spec in state_rows.items():
            assert math.isclose(
                spec.value, ht2_states[postal] * control / ht2_us, rel_tol=1e-12
            )
        states_total = math.fsum(spec.value for spec in state_rows.values())
        assert math.isclose(
            states_total, control * sum(ht2_states.values()) / ht2_us, rel_tol=1e-12
        )
        assert states_total <= control * (1 + 1e-12)

        cd = _congressional_district_capital_gains_specs(registry).values()
        assert {spec.metadata["ledger_geography_level"] for spec in cd} == {
            "congressional_district"
        }
        assert len(cd) == 2 * len(two_district_states)
        raw = {
            f"5001900US{fips}0{number}": float(value)
            for (_postal, fips), pair in zip(
                two_district_states, districts, strict=True
            )
            for number, value in enumerate(pair, start=1)
        }
        blocks: dict[str, list] = {}
        for spec in cd:
            parent = specs[spec.metadata["cross_grain_parent"]]
            postal = next(
                postal for postal, row in state_rows.items() if row.name == parent.name
            )
            pair = districts[[p for p, _ in two_district_states].index(postal)]
            assert math.isclose(
                spec.value,
                raw[spec.metadata["ledger_geography_id"]] / sum(pair) * parent.value,
                rel_tol=1e-12,
            )
            assert spec.metadata["uprating_index_source_record_id"] == _CG_T14_RETURNS
            blocks.setdefault(postal, []).append(spec.value)
        assert set(blocks) == {postal for postal, _ in two_district_states}
        for postal, block in blocks.items():
            assert math.isclose(
                math.fsum(block), state_rows[postal].value, rel_tol=1e-12
            )

    check()


# Generated feeds (review of microcosm#1791, step 6). A toy district feed:
# two district files, Hawaii's two seats and the one seat of the District of
# Columbia, which the IRS numbers 98 and the crosswalk 00.
_CG_MEASURES = ("net_capital_gains_returns", "net_capital_gains_amount")
_TOY_FILES = ("congressional_district_2022", "congressional_district_2024")
_TOY_SEATS = ("01", "02")
_TOY_DC_SOURCE = "5001700US1100"
_TOY_CROSSWALKS = {
    "one_to_one": [
        *(
            {
                "source_geography_id": f"5001700US15{seat}",
                "target_geography_id": f"5001900US15{seat}",
                "weight": 1.0,
            }
            for seat in _TOY_SEATS
        ),
        {
            "source_geography_id": _TOY_DC_SOURCE,
            "target_geography_id": "5001900US1100",
            "weight": 1.0,
        },
    ],
    # Each Hawaii seat of the old plan splits evenly across both new ones.
    "even_split": [
        *(
            {
                "source_geography_id": f"5001700US15{source}",
                "target_geography_id": f"5001900US15{target}",
                "weight": 1.0,
            }
            for source in _TOY_SEATS
            for target in _TOY_SEATS
        ),
        {
            "source_geography_id": _TOY_DC_SOURCE,
            "target_geography_id": "5001900US1100",
            "weight": 1.0,
        },
    ],
}


@dataclasses.dataclass(frozen=True)
class _ToyRows:
    """One district file's rows of one measure at one tax year.

    ``hi[i]`` holds the values of the rows of Hawaii seat ``_TOY_SEATS[i]``:
    none, one, or two (one source row twice, under two fact ids). ``dc`` is
    how the file gives the D.C. seat: ``"district"`` (a row at seat 98),
    ``"state"`` (the state total), ``"both"`` or ``"none"``. ``us`` is the
    file's own US row, or ``None``. ``bare`` says which rows leave
    ``income_range`` out of their dimensions, which the compile reads as
    ``all``: every row (``True``), none, or the rows that it names
    (``_TOY_ROWS``).
    """

    hi: tuple[tuple[int, ...], tuple[int, ...]] = ((), ())
    dc: str = "none"
    dc_value: int = 1
    us: int | None = None
    bare: bool | frozenset[str] = False

    def leaves_out(self, row: str) -> bool:
        """Whether a row leaves ``income_range`` out."""

        return self.bare is True or (self.bare is not False and row in self.bare)


#: The rows that a toy file can hold, as ``_ToyRows.bare`` names them.
_TOY_ROWS = (
    *(f"hi_{seat}{twin}" for seat in _TOY_SEATS for twin in ("", ".twin")),
    "dc_98",
    "dc_total",
    "us",
)


def _toy_fact(entry, row, value, level, geography_id, *, copy=0, bare=False):
    """One row of a toy file: ``entry`` is ``(file, year, measure)``.

    ``copy`` 1 gives the same row under a second fact id. ``bare`` leaves
    ``income_range`` out of the dimensions.
    """

    file, year, measure = entry
    record_set = f"irs_soi.ty{year}.{file}.all_returns"
    dimensions = (
        {"filing_status": "all"}
        if bare
        else {"income_range": "all", "filing_status": "all"}
    )
    return _dynamic_ledger_fact(
        source_record_id=f"{record_set}.{row}.{measure}" + ".twin" * copy,
        source_name="irs_soi",
        measure_id=measure,
        value=float(value),
        period_value=year,
        geography_level=level,
        geography_id=geography_id,
        dimensions=dimensions,
        layout_record_set_id=record_set,
        groupby_dimension="irs_soi.congressional_district",
        groupby_value_id=row,
    )


def _toy_district_feed(entries, *, ht2_dc: bool, ht2_hi: bool) -> list[dict]:
    """The feed of ``entries`` (``{(file, year, measure): _ToyRows}``).

    Historic Table 2 gives its US and California rows of tax year 2022, and
    with ``ht2_hi`` Hawaii's rows (8 and 80), the parents of the district
    rows; with ``ht2_dc`` it gives a D.C. state total of 5 for each measure.
    Table 1.4 gives the control of tax year 2023. A count of returns has the
    unit ``count``, as in the feed; the shared builders give ``usd``.
    """

    facts = [
        *packaged_reference_facts(),
        *_capital_gains_ht2_facts(),
        *(_capital_gains_ht2_hawaii_facts() if ht2_hi else ()),
        *_capital_gains_t14_facts(),
    ]
    for entry, rows in entries.items():
        for seat, values in zip(_TOY_SEATS, rows.hi, strict=True):
            facts += [
                _toy_fact(
                    entry,
                    f"hi_{seat}",
                    value,
                    "congressional_district",
                    f"5001700US15{seat}",
                    copy=copy,
                    bare=rows.leaves_out(f"hi_{seat}" + ".twin" * copy),
                )
                for copy, value in enumerate(values)
            ]
        if rows.dc in ("district", "both"):
            facts.append(
                _toy_fact(
                    entry,
                    "dc_98",
                    rows.dc_value,
                    "congressional_district",
                    "5001700US1198",
                    bare=rows.leaves_out("dc_98"),
                )
            )
        if rows.dc in ("state", "both"):
            facts.append(
                _toy_fact(
                    entry,
                    "dc_total",
                    rows.dc_value,
                    "state",
                    "0400000US11",
                    bare=rows.leaves_out("dc_total"),
                )
            )
        if rows.us is not None:
            facts.append(
                _toy_fact(
                    entry,
                    "us",
                    rows.us,
                    "country",
                    "0100000US",
                    bare=rows.leaves_out("us"),
                )
            )
    if ht2_dc:
        facts += [
            _soi_capital_gains_fact(
                2022,
                source_record_id=f"irs_soi.ty2022.historic_table_2.dc.all.{measure}",
                measure_id=measure,
                geography_level="state",
                geography_id="0400000US11",
                value=5.0,
            )
            for measure in _CG_MEASURES
        ]
    for fact in facts:
        if fact["observed_measure"]["source_measure_id"] == _CG_MEASURES[0]:
            fact["observed_measure"]["unit"] = "count"
    return facts


#: The reasons for which the compile refuses a generated feed, each by its
#: class and its words: a feed that the compile cannot read as one surface
#: is refused at compile, with its reason (review of microcosm#1791, step 6).
_TOY_REFUSALS = (
    # Two values of one row, one quantity of the latest vintage, or one column.
    (LedgerRowConflictError, "with different values"),
    (LedgerCellConflictError, "with different values"),
    (ValueError, "and no congressional-district crosswalk"),
    (ValueError, "has no state parent in either vintage"),
    (ValueError, "a child holds a share of its parent's period"),
    (ValueError, "does not hold the declared members"),
    (ValueError, "binds only as shares of a control"),
    (ValueError, "Two district-file state specs measure"),
    # The districts of one state row from two files (round 1, C1), or with a
    # ledger filter written two ways: two concepts of the local loss.
    (ValueError, "the districts of one state row are one concept of the local loss"),
    (TargetInvariantError, "The compiled registry breaks"),
)

_PLACE_KEYS = frozenset({"state_fips", "congressional_district_geoid", "county_fips"})


def _place_free(column: tuple) -> tuple:
    """A column without its place: the column of a block."""

    return tuple(field for field in column if field[0] not in _PLACE_KEYS)


def _assert_the_registry_holds_its_invariants(registry) -> None:
    """The invariants of microcosm#1760, read from a saved registry: each
    column has one target (I3); each district row nests in a state row of its
    column that is a target, at its period and aging factor, and the district
    rows of a state row add up to it (I2); one factor scales each block, and
    each district row is its value before the pass times that factor (I1).
    The loss of the local release takes each block."""

    specs = registry.specs
    by_name = {spec.name: spec for spec in specs}
    columns = [us_target_quantity(spec) for spec in specs]
    named = [column for column in columns if column is not None]
    assert len(named) == len(set(named)), "one column has two targets"
    blocks: dict[str, list] = collections.defaultdict(list)
    for spec in specs:
        if spec.metadata.get("ledger_geography_level") != "congressional_district":
            continue
        parent = by_name[spec.metadata[PARENT_KEY]]
        assert parent.metadata["ledger_geography_level"] == "state"
        # A district row holds a share of its state row's value at its period.
        assert spec.period == parent.period, spec.name
        assert spec.metadata.get("aging_factor") == parent.metadata.get(
            "aging_factor"
        ), spec.name
        assert _place_free(us_target_quantity(parent)) == _place_free(
            us_target_quantity(spec)
        )
        blocks[parent.name].append(spec)
    for parent_name, children in blocks.items():
        assert math.isclose(
            math.fsum(child.value for child in children),
            by_name[parent_name].value,
            rel_tol=1e-9,
        ), parent_name
        assert len({child.metadata[FACTOR_KEY] for child in children}) == 1
        for child in children:
            assert math.isclose(
                child.value,
                float(child.metadata[VALUE_BEFORE_KEY])
                * float(child.metadata[FACTOR_KEY]),
                rel_tol=1e-9,
            ), child.name
        target_loss_weights.us_acs_local_target_loss_weights(children)


_R, _A = _CG_MEASURES
_F22, _F24 = _TOY_FILES
#: The cases of the reviews of microcosm#1791 (rounds 1 to 6), and one that
#: this property found, as feeds.
_TOY_REVIEW_CASES = {
    "each file divides by its own total (round 1, C1)": {
        "entries": {
            (_F22, 2022, _R): _ToyRows(hi=((2,), ()), us=10),
            (_F24, 2022, _R): _ToyRows(hi=((), (3,))),
        },
    },
    "a source seat twice (round 1, C2)": {
        "entries": {
            (_F22, 2022, _R): _ToyRows(hi=((2, 2), (3,)), dc="district", dc_value=5)
        },
        "crosswalk": "one_to_one",
    },
    "a missing source seat that an even split hides (round 1, C2)": {
        "entries": {
            (_F22, 2022, _R): _ToyRows(hi=((2,), ()), dc="district", dc_value=5)
        },
        "crosswalk": "even_split",
    },
    "a one-shot crosswalk (round 1, A1)": {
        "entries": {
            (_F22, 2022, _R): _ToyRows(hi=((2,), (3,)), dc="district", dc_value=5)
        },
        "crosswalk": "one_to_one",
        "one_shot": True,
    },
    "two files of one quantity (round 2, C3)": {
        "entries": {
            (_F22, 2022, _R): _ToyRows(hi=((2,), (3,)), us=10),
            (_F24, 2022, _R): _ToyRows(hi=((2,), (3,)), us=20),
        },
    },
    "one file at two tax years is one source (round 2)": {
        "entries": {
            (_F22, 2022, _R): _ToyRows(hi=((2,), (3,))),
            (_F22, 2023, _R): _ToyRows(hi=((1,), (3,))),
        },
    },
    "the D.C. seat from the file's state total (round 2, A2)": {
        "entries": {
            (_F22, 2022, _R): _ToyRows(hi=((1,), (3,)), dc="state", dc_value=4)
        },
        "crosswalk": "one_to_one",
    },
    "a second file's D.C. row beside that fill (round 2, A2)": {
        "entries": {
            (_F22, 2022, _R): _ToyRows(hi=((1,), (3,)), dc="state", dc_value=4),
            (_F24, 2022, _R): _ToyRows(dc="district", dc_value=4, us=10),
        },
        "crosswalk": "one_to_one",
    },
    "a file with only a D.C. state total and a US row (round 3, C3)": {
        "entries": {
            (_F22, 2022, _R): _ToyRows(hi=((1,), (3,)), dc="state", dc_value=4),
            (_F24, 2022, _R): _ToyRows(dc="state", dc_value=6, us=10),
        },
        "crosswalk": "one_to_one",
    },
    "a Historic Table 2 state total that fills the D.C. seat (round 3, C3)": {
        "entries": {
            (_F22, 2022, _R): _ToyRows(hi=((1,), (3,)), dc="state", dc_value=4)
        },
        "crosswalk": "one_to_one",
        "ht2_dc": True,
    },
    "one file leaves income_range=all out (round 4, C3)": {
        "entries": {
            (_F22, 2022, _R): _ToyRows(hi=((2,), (3,)), us=10),
            (_F24, 2022, _R): _ToyRows(hi=((2,), (3,)), us=20, bare=True),
        },
    },
    "a gap of one file never copies another file's own seat (round 4, C4)": {
        "entries": {
            (_F22, 2022, _R): _ToyRows(dc="both", dc_value=5, us=10),
            (_F24, 2022, _R): _ToyRows(hi=((1,), (3,)), us=4),
        },
        "crosswalk": "one_to_one",
    },
    "two files of one value are one target (round 4, A3)": {
        "entries": {
            (_F22, 2022, _R): _ToyRows(hi=((2,), (3,)), us=10),
            (_F24, 2022, _R): _ToyRows(hi=((2,), (3,)), us=10),
        },
    },
    "the copy that national_state keeps stays (round 5, C5)": {
        "entries": {(_F22, 2022, _R): _ToyRows(dc="state", dc_value=1, us=20)},
        "ht2_dc": True,
    },
    "a newer year that leaves income_range out wins (round 5, C6)": {
        "entries": {
            (_F22, 2022, _A): _ToyRows(dc="district", dc_value=1),
            (_F22, 2023, _A): _ToyRows(dc="district", dc_value=1, us=2, bare=True),
        },
    },
    "the newer year wins with one value too (round 5, C6)": {
        "entries": {
            (_F22, 2022, _A): _ToyRows(dc="district", dc_value=1),
            (_F22, 2023, _A): _ToyRows(dc="district", dc_value=1, us=1, bare=True),
        },
    },
    "the rows of one file write all income two ways (round 6, C7)": {
        "entries": {
            (_F22, 2022, _R): _ToyRows(
                hi=((2,), (3,)), us=10, bare=frozenset({"hi_02"})
            )
        },
        "crosswalk": "even_split",
    },
    "one seat twice, written two ways, with two values (round 6)": {
        "entries": {
            (_F22, 2022, _R): _ToyRows(
                hi=((2, 5), ()), us=10, bare=frozenset({"hi_01.twin"})
            )
        },
    },
    "one seat twice, written two ways, with one value (round 6)": {
        "entries": {
            (_F22, 2022, _R): _ToyRows(
                hi=((2, 2), ()), us=10, bare=frozenset({"hi_01.twin"})
            )
        },
    },
    # Found by this property (microcosm#1760): the two seats of one file, each
    # written its own way, are two concepts of the local loss, which refused
    # the block after the engine pass; the compile refuses it now.
    "two seats of one file, written two ways (microcosm#1760)": {
        "entries": {
            (_F22, 2022, _R): _ToyRows(hi=((1,), (1,)), bare=frozenset({"hi_01"}))
        },
    },
}


def test_generated_district_feeds_hold_the_invariants_or_refuse_by_name() -> None:
    """Property over generated feeds (review of microcosm#1791, step 6): one
    or two district files, at one or two tax years, with either measure; each
    gives Hawaii's two seats none, one or two rows, the D.C. seat as a
    district row, a state total, both or nothing, and a US row or none; each
    row states ``income_range=all`` or leaves it out; Historic Table 2 may
    give Hawaii's state rows and a D.C. state total. The compile runs with no
    crosswalk or with one of two, read from a list or a one-shot iterator.

    The compile gives a registry that holds the invariants
    (``_assert_the_registry_holds_its_invariants``, read from outside the
    compile), or it refuses with one of the reasons of ``_TOY_REFUSALS``. A
    seat is drawn twice only for a file with no US row. The draw favours one
    file, tax year 2022, a crosswalk and Historic Table 2's Hawaii rows (of
    tax year 2022), without which every district row refuses. The examples are the cases of the reviews of
    microcosm#1791, with the one-to-one crosswalk where a case names none and
    Historic Table 2's Hawaii rows as the parents of their district rows."""

    pytest.importorskip("hypothesis")
    from hypothesis import example, given, settings
    from hypothesis import strategies as st

    values = st.integers(min_value=1, max_value=1_000)
    rows = st.builds(
        _ToyRows,
        hi=st.tuples(*(st.lists(values, max_size=2).map(tuple) for _ in _TOY_SEATS)),
        dc=st.sampled_from(("none", "district", "state", "both")),
        dc_value=values,
        us=st.none() | values,
        bare=st.booleans() | st.frozensets(st.sampled_from(_TOY_ROWS)),
    ).map(
        lambda drawn: (
            drawn
            if drawn.us is None
            else dataclasses.replace(drawn, hi=tuple(seat[:1] for seat in drawn.hi))
        )
    )
    keys = st.tuples(
        st.sampled_from(_TOY_FILES),
        st.sampled_from((2022, 2022, 2023)),
        st.sampled_from(_CG_MEASURES),
    )

    @settings(max_examples=60, deadline=None)
    @given(
        entries=st.one_of(
            st.dictionaries(keys, rows, min_size=1, max_size=1),
            st.dictionaries(keys, rows, min_size=2, max_size=3),
        ),
        crosswalk=st.sampled_from(("one_to_one", "even_split", "one_to_one", None)),
        one_shot=st.booleans(),
        ht2_dc=st.booleans(),
        ht2_hi=st.sampled_from((True, True, False)),
    )
    def check(entries, crosswalk, one_shot, ht2_dc, ht2_hi):
        rows = None if crosswalk is None else _TOY_CROSSWALKS[crosswalk]
        try:
            registry = compile_us_fiscal_target_registry(
                _toy_district_feed(entries, ht2_dc=ht2_dc, ht2_hi=ht2_hi),
                congressional_district_vintage_crosswalk=(
                    iter(rows) if rows is not None and one_shot else rows
                ),
                allow_unaged_dollar_targets=True,
            )
        except ValueError as error:
            assert any(
                isinstance(error, kind) and words in str(error)
                for kind, words in _TOY_REFUSALS
            ), f"{type(error).__name__}: {error}"
            return
        _assert_the_registry_holds_its_invariants(registry)

    for case in _TOY_REVIEW_CASES.values():
        check = example(
            **{
                "crosswalk": "one_to_one",
                "one_shot": False,
                "ht2_dc": False,
                "ht2_hi": True,
                **case,
            }
        )(check)
    check()


def test_cross_period_soi_taxable_interest_agi_slice_without_total_is_dropped() -> None:
    source_record_id = (
        "irs_soi.ty2022.historic_table_2.us.200k_to_500k.taxable_interest_amount"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_taxable_interest_fact(
                2022,
                source_record_id=source_record_id,
                value=21_000_000_000,
                income_range="200k_to_500k",
                lower=200_000,
                upper=500_000,
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    assert source_record_id not in {spec.name for spec in registry.specs}


@pytest.mark.usefixtures("filing_season_as_a_full_year")
def test_cross_period_soi_eitc_decomposition_uses_latest_source_backed_total() -> None:
    source_record_id = (
        "irs_soi.ty2023.table_2_5.eitc_by_agi_children.one_qualifying_child."
        "25k_to_30k.eitc_total"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_eitc_total_fact(
                2023,
                measure_id="total_earned_income_credit_amount",
                value=66_270_000_000,
            ),
            _soi_eitc_filing_season_total_fact(
                measure_id="total_earned_income_credit_amount",
                value=69_041_649_000,
            ),
            _soi_eitc_child_fact(
                2023,
                source_record_id=source_record_id,
                measure_id="eitc_total",
                value=66_270_000,
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    spec = {spec.name: spec for spec in registry.specs}[source_record_id]
    assert spec.value == 69_041_649
    assert spec.metadata["uprating_index"] == "total_eitc_amount"
    assert spec.metadata["uprating_index_source_period"] == "2024"
    assert spec.metadata["uprating_index_source_record_id"] == (
        "irs_soi.ty2024.filing_season_week47.eitc_all_returns."
        "earned_income_credit.total_earned_income_credit_amount"
    )
    assert spec.metadata["uprating_factor"] == "1.04182358533273"


def test_a_partial_year_total_is_no_newer_eitc_total() -> None:
    """With the packaged register the filing-season rows bind no target, so
    the Table 2.5 total of the cells' own year is the active total (fix 3 of
    microcosm#1760): the cell keeps its share of it."""

    source_record_id = (
        "irs_soi.ty2023.table_2_5.eitc_by_agi_children.one_qualifying_child."
        "25k_to_30k.eitc_total"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_eitc_total_fact(
                2023,
                measure_id="total_earned_income_credit_amount",
                value=66_270_000_000,
            ),
            _soi_eitc_filing_season_total_fact(
                measure_id="total_earned_income_credit_amount",
                value=69_041_649_000,
            ),
            _soi_eitc_child_fact(
                2023,
                source_record_id=source_record_id,
                measure_id="eitc_total",
                value=66_270_000,
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    by_name = {spec.name: spec for spec in registry.specs}
    assert not [name for name in by_name if "filing_season" in name]
    spec = by_name[source_record_id]
    assert spec.value == 66_270_000
    assert spec.metadata["uprating_index_source_period"] == "2023"
    assert spec.metadata["uprating_index_source_record_id"] == (
        "irs_soi.ty2023.table_2_5.eitc_all_returns.total."
        "total_earned_income_credit_amount"
    )
    assert spec.metadata["uprating_factor"] == "1"


@pytest.mark.usefixtures("filing_season_as_a_full_year")
def test_cross_period_soi_eitc_decomposition_prefers_agi_specific_factor() -> None:
    amount_source_record_id = (
        "irs_soi.ty2023.table_2_5.eitc_by_agi_children.one_qualifying_child."
        "25k_to_30k.eitc_total"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_eitc_filing_season_total_fact(
                measure_id="total_earned_income_credit_amount",
                value=1_000,
            ),
            _soi_eitc_filing_season_agi_fact(
                measure_id="total_earned_income_credit_amount",
                value=100,
                income_range="25k_to_30k",
                lower=25_000,
                upper=30_000,
            ),
            _soi_eitc_child_fact(
                2023,
                source_record_id=(
                    "irs_soi.ty2023.table_2_5.eitc_by_agi_children."
                    "no_qualifying_children.25k_to_30k.eitc_total"
                ),
                measure_id="eitc_total",
                value=5,
                child_group="no_qualifying_children",
            ),
            _soi_eitc_child_fact(
                2023,
                source_record_id=amount_source_record_id,
                measure_id="eitc_total",
                value=25,
            ),
            _soi_eitc_child_fact(
                2023,
                source_record_id=(
                    "irs_soi.ty2023.table_2_5.eitc_by_agi_children."
                    "two_qualifying_children.25k_to_30k.eitc_total"
                ),
                measure_id="eitc_total",
                value=15,
                child_group="two_qualifying_children",
            ),
            _soi_eitc_child_fact(
                2023,
                source_record_id=(
                    "irs_soi.ty2023.table_2_5.eitc_by_agi_children."
                    "three_or_more_qualifying_children.25k_to_30k.eitc_total"
                ),
                measure_id="eitc_total",
                value=5,
                child_group="three_or_more_qualifying_children",
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    spec = {spec.name: spec for spec in registry.specs}[amount_source_record_id]
    assert spec.value == 50
    assert spec.metadata["uprating_index"] == "agi_eitc_amount"
    assert spec.metadata["uprating_agi_lower_bound"] == "25000"
    assert spec.metadata["uprating_agi_upper_bound"] == "30000"
    assert spec.metadata["uprating_index_source_record_id"] == (
        "irs_soi.ty2024.filing_season_week47.eitc_by_agi."
        "25k_to_30k.total_earned_income_credit_amount"
    )
    assert spec.metadata["uprating_factor"] == "2"


@pytest.mark.usefixtures("filing_season_as_a_full_year")
def test_cross_period_soi_eitc_open_ended_decomposition_combines_agi_bins() -> None:
    amount_source_record_id = (
        "irs_soi.ty2023.table_2_5.eitc_by_agi_children.one_qualifying_child."
        "50k_plus.eitc_total"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_eitc_filing_season_total_fact(
                measure_id="total_earned_income_credit_amount",
                value=1_000,
            ),
            _soi_eitc_filing_season_agi_fact(
                measure_id="total_earned_income_credit_amount",
                value=80,
                income_range="50k_to_75k",
                lower=50_000,
                upper=75_000,
            ),
            _soi_eitc_filing_season_agi_fact(
                measure_id="total_earned_income_credit_amount",
                value=20,
                income_range="75k_to_100k",
                lower=75_000,
                upper=100_000,
            ),
            _soi_eitc_filing_season_agi_fact(
                measure_id="total_earned_income_credit_amount",
                value=0,
                income_range="100k_plus",
                lower=100_000,
                upper=None,
            ),
            _soi_eitc_child_fact(
                2023,
                source_record_id=(
                    "irs_soi.ty2023.table_2_5.eitc_by_agi_children."
                    "no_qualifying_children.50k_plus.eitc_total"
                ),
                measure_id="eitc_total",
                value=5,
                income_range="50k_plus",
                child_group="no_qualifying_children",
                lower=50_000,
                upper=None,
            ),
            _soi_eitc_child_fact(
                2023,
                source_record_id=amount_source_record_id,
                measure_id="eitc_total",
                value=25,
                income_range="50k_plus",
                lower=50_000,
                upper=None,
            ),
            _soi_eitc_child_fact(
                2023,
                source_record_id=(
                    "irs_soi.ty2023.table_2_5.eitc_by_agi_children."
                    "two_qualifying_children.50k_plus.eitc_total"
                ),
                measure_id="eitc_total",
                value=10,
                income_range="50k_plus",
                child_group="two_qualifying_children",
                lower=50_000,
                upper=None,
            ),
            _soi_eitc_child_fact(
                2023,
                source_record_id=(
                    "irs_soi.ty2023.table_2_5.eitc_by_agi_children."
                    "three_or_more_qualifying_children.50k_plus.eitc_total"
                ),
                measure_id="eitc_total",
                value=10,
                income_range="50k_plus",
                child_group="three_or_more_qualifying_children",
                lower=50_000,
                upper=None,
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    spec = {spec.name: spec for spec in registry.specs}[amount_source_record_id]
    assert spec.value == 50
    assert spec.metadata["uprating_index"] == "agi_eitc_amount"
    assert spec.metadata["uprating_agi_lower_bound"] == "50000"
    assert spec.metadata["uprating_agi_upper_bound"] == "inf"
    assert spec.metadata["uprating_index_source_record_ids"] == (
        "irs_soi.ty2024.filing_season_week47.eitc_by_agi."
        "50k_to_75k.total_earned_income_credit_amount,"
        "irs_soi.ty2024.filing_season_week47.eitc_by_agi."
        "75k_to_100k.total_earned_income_credit_amount,"
        "irs_soi.ty2024.filing_season_week47.eitc_by_agi."
        "100k_plus.total_earned_income_credit_amount"
    )
    assert spec.metadata["uprating_factor"] == "2"


@pytest.mark.usefixtures("filing_season_as_a_full_year")
def test_cross_period_soi_eitc_uprating_ignores_state_agi_control() -> None:
    amount_source_record_id = (
        "irs_soi.ty2023.table_2_5.eitc_by_agi_children.one_qualifying_child."
        "25k_to_30k.eitc_total"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_eitc_total_fact(
                2023,
                measure_id="total_earned_income_credit_amount",
                value=500,
            ),
            _soi_eitc_filing_season_total_fact(
                measure_id="total_earned_income_credit_amount",
                value=1_000,
            ),
            _soi_eitc_filing_season_agi_fact(
                measure_id="total_earned_income_credit_amount",
                value=10,
                income_range="25k_to_30k",
                lower=25_000,
                upper=30_000,
                geography_level="state",
                geography_id="0400000US06",
            ),
            _soi_eitc_child_fact(
                2023,
                source_record_id=amount_source_record_id,
                measure_id="eitc_total",
                value=25,
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    spec = {spec.name: spec for spec in registry.specs}[amount_source_record_id]
    assert spec.value == 50
    assert spec.metadata["uprating_index"] == "total_eitc_amount"
    assert spec.metadata["uprating_factor"] == "2"


@pytest.mark.usefixtures("filing_season_as_a_full_year")
def test_cross_period_soi_eitc_uprating_requires_complete_agi_interval() -> None:
    amount_source_record_id = (
        "irs_soi.ty2023.table_2_5.eitc_by_agi_children.one_qualifying_child."
        "50k_plus.eitc_total"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_eitc_total_fact(
                2023,
                measure_id="total_earned_income_credit_amount",
                value=500,
            ),
            _soi_eitc_filing_season_total_fact(
                measure_id="total_earned_income_credit_amount",
                value=1_000,
            ),
            _soi_eitc_filing_season_agi_fact(
                measure_id="total_earned_income_credit_amount",
                value=80,
                income_range="50k_to_75k",
                lower=50_000,
                upper=75_000,
            ),
            _soi_eitc_child_fact(
                2023,
                source_record_id=amount_source_record_id,
                measure_id="eitc_total",
                value=25,
                income_range="50k_plus",
                lower=50_000,
                upper=None,
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    spec = {spec.name: spec for spec in registry.specs}[amount_source_record_id]
    assert spec.value == 50
    assert spec.metadata["uprating_index"] == "total_eitc_amount"
    assert spec.metadata["uprating_factor"] == "2"


@pytest.mark.usefixtures("filing_season_as_a_full_year")
def test_cross_period_soi_eitc_returns_uprate_to_filing_season_total() -> None:
    source_record_id = (
        "irs_soi.ty2023.table_2_5.eitc_by_agi_children.one_qualifying_child."
        "25k_to_30k.eitc_returns"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _soi_eitc_total_fact(
                2023,
                measure_id="total_earned_income_credit_returns",
                value=24_439_936,
            ),
            _soi_eitc_filing_season_total_fact(
                measure_id="total_earned_income_credit_returns",
                value=23_837_149,
            ),
            _soi_eitc_child_fact(
                2023,
                source_record_id=source_record_id,
                measure_id="eitc_returns",
                value=24_439.936,
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    spec = {spec.name: spec for spec in registry.specs}[source_record_id]
    assert spec.value == 23_837.149
    assert spec.metadata["uprating_index"] == "total_eitc_returns"
    assert spec.metadata["uprating_index_source_period"] == "2024"
    assert spec.metadata["uprating_index_source_record_id"] == (
        "irs_soi.ty2024.filing_season_week47.eitc_all_returns."
        "earned_income_credit.total_earned_income_credit_returns"
    )
    assert spec.metadata["uprating_factor"] == "0.975335982876551"


def test_soi_eitc_layout_child_count_filter_reaches_compiled_target() -> None:
    source_record_id = (
        "irs_soi.ty2024.state_2022.us.eitc_three_or_more_children_returns."
        "three_or_more_qualifying_children.return_count"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=source_record_id,
                source_name="irs_soi",
                measure_id="return_count",
                value=3_080_790,
                period_value=2024,
                dimensions={"income_range": "all", "filing_status": "all"},
                layout_record_set_id=(
                    "irs_soi.ty2024.state_2022.us.eitc_three_or_more_children_returns"
                ),
                groupby_dimension=("us.tax.earned_income_credit_qualifying_children"),
                groupby_value_id="three_or_more_qualifying_children",
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    spec = specs[source_record_id]
    assert spec.family == "irs_soi"
    assert spec.metadata["variable"] == "eitc"
    assert spec.metadata["base_variable"] == "eitc"
    assert spec.metadata["measure_mode"] == "indicator_sum"
    assert "count" not in spec.metadata
    assert (
        spec.metadata["ledger_filter_eitc_child_count"]
        == "three_or_more_qualifying_children"
    )


def test_soi_form_w2_social_security_tips_return_count_targets_tip_income(
    monkeypatch,
) -> None:
    source_record_id = (
        "irs_soi.ty2024.form_w2_social_security_tips."
        "box_7_social_security_tips.return_count"
    )
    # Decision d179 drops every vintage of this cell (the #451 ty2023
    # exclusion is all-vintage scoped). This test pins only the variable
    # mapping, so it lifts that scope and allowlists its own id, which the
    # compile would otherwise refuse as another vintage of the exclusion.
    monkeypatch.setattr(
        fiscal_targets,
        "US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS",
        US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS
        - {_W2_TIPS_RETURN_COUNT.format(year=2023)},
    )
    monkeypatch.setitem(
        US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES,
        source_record_id,
        "test: mapping only",
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=source_record_id,
                source_name="irs_soi",
                measure_id="return_count",
                value=6_038_613,
                period_value=2024,
                layout_record_set_id="irs_soi.ty2024.form_w2_social_security_tips",
                groupby_dimension="irs_soi.form_w2_item",
                groupby_value_id="box_7_social_security_tips",
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    spec = specs[source_record_id]
    assert spec.family == "irs_soi"
    assert spec.metadata["variable"] == "tip_income"
    assert spec.metadata["base_variable"] == "tip_income"
    assert spec.metadata["measure_mode"] == "indicator_sum"
    assert "count" not in spec.metadata


def test_soi_form_w2_social_security_tips_amount_targets_tip_income() -> None:
    # microcosm#451 item 3: the W-2 Box 7 dollar aggregate binds as a sum-mode
    # tip_income target (the generic "amount" measure id routes through the
    # form_w2_item layout override, not the measure-id maps).
    source_record_id = (
        "irs_soi.ty2024.form_w2_social_security_tips.box_7_social_security_tips.amount"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=source_record_id,
                source_name="irs_soi",
                measure_id="amount",
                value=26_786_522_000,
                period_value=2024,
                layout_record_set_id="irs_soi.ty2024.form_w2_social_security_tips",
                groupby_dimension="irs_soi.form_w2_item",
                groupby_value_id="box_7_social_security_tips",
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    spec = specs[source_record_id]
    assert spec.family == "irs_soi"
    assert spec.metadata["variable"] == "tip_income"
    assert spec.metadata["base_variable"] == "tip_income"
    assert spec.metadata["measure_mode"] == "sum"
    assert spec.metadata["target_role"] == "w2_social_security_tips_total"


def test_age_targets_chains_w2_tips_through_soi_wages_bridge() -> None:
    # The tips dollar fact is TY2020 — before the CBO projection span — so
    # aging must chain: SOI wages actuals bridge 2020 -> 2023 (the earliest
    # CBO year supplied), then the CBO wages series carries 2023 -> 2024.
    source_record_id = (
        "irs_soi.ty2020.form_w2_social_security_tips.box_7_social_security_tips.amount"
    )
    facts = [
        *packaged_reference_facts(),
        _dynamic_ledger_fact(
            source_record_id=source_record_id,
            source_name="irs_soi",
            measure_id="amount",
            value=26_786_522_000,
            period_value=2020,
            layout_record_set_id="irs_soi.ty2020.form_w2_social_security_tips",
            groupby_dimension="irs_soi.form_w2_item",
            groupby_value_id="box_7_social_security_tips",
        ),
        _dynamic_ledger_fact(
            source_record_id="irs_soi.ty2020.table_1_4.all.wages_salaries_amount",
            source_name="irs_soi",
            measure_id="wages_salaries_amount",
            value=8_416_495_535_000,
            period_value=2020,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id="irs_soi.ty2020.table_1_4",
            groupby_dimension="us:statutes/26/62#adjusted_gross_income",
            groupby_value_id="all",
        ),
        _dynamic_ledger_fact(
            source_record_id="irs_soi.ty2023.table_1_4.all.wages_salaries_amount",
            source_name="irs_soi",
            measure_id="wages_salaries_amount",
            value=10_000_000_000_000,
            period_value=2023,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id="irs_soi.ty2023.table_1_4",
            groupby_dimension="us:statutes/26/62#adjusted_gross_income",
            groupby_value_id="all",
        ),
        _cbo_income_source_projection_fact(
            2023, "wages_and_salaries", value=10_200_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2024, "wages_and_salaries", value=10_700_000_000_000
        ),
    ]

    registry = compile_us_fiscal_target_registry(
        facts,
        target_period=2024,
        age_targets=True,
        allow_unaged_dollar_targets=True,
    )

    spec = _aged_spec_by_source_record_id(registry, source_record_id)
    expected_factor = (10_000_000_000_000 / 8_416_495_535_000) * (
        10_700_000_000_000 / 10_200_000_000_000
    )
    assert spec.metadata["basis"] == "projection"
    assert abs(float(spec.metadata["aging_factor"]) - expected_factor) < 1e-9
    assert spec.metadata["aging_factor_source"].startswith("chained:")
    assert "wages_salaries_amount" in spec.metadata["aging_factor_source"]
    assert abs(spec.value - 26_786_522_000 * expected_factor) < 1.0


def _w2_tips_chain_facts(*, tips_year: int, raw_r2_key: str | None = None):
    """Tips amount plus the SOI wages bridge and CBO wages projections."""
    tips = _dynamic_ledger_fact(
        source_record_id=_W2_TIPS_AMOUNT.format(year=tips_year),
        source_name="irs_soi",
        measure_id="amount",
        value=26_786_522_000,
        period_value=tips_year,
        layout_record_set_id=f"irs_soi.ty{tips_year}.form_w2_social_security_tips",
        groupby_dimension="irs_soi.form_w2_item",
        groupby_value_id="box_7_social_security_tips",
    )
    tips["assertion"] = "observation"
    if raw_r2_key is not None:
        tips["source"]["raw_r2_key"] = raw_r2_key
    wages = [
        _dynamic_ledger_fact(
            source_record_id=f"irs_soi.ty{year}.table_1_4.all.wages_salaries_amount",
            source_name="irs_soi",
            measure_id="wages_salaries_amount",
            value=value,
            period_value=year,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id=f"irs_soi.ty{year}.table_1_4",
            groupby_dimension="us:statutes/26/62#adjusted_gross_income",
            groupby_value_id="all",
        )
        for year, value in ((2020, 8_416_495_535_000), (2023, 10_000_000_000_000))
    ]
    return [
        *packaged_reference_facts(),
        tips,
        *wages,
        _cbo_income_source_projection_fact(
            2023, "wages_and_salaries", value=10_200_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2024, "wages_and_salaries", value=10_700_000_000_000
        ),
    ]


_W2_RAW_R2_KEY = (
    "raw/irs_soi/soi-w2-statistics-2020/2020/"
    "1178d77618cc1d2f873506909eeec660f36e3599854f31337f9dcaec6cfc442f/"
    "20in04w2all.xlsx"
)


def test_age_targets_reads_a_restamped_w2_tips_amount_at_its_data_year(
    reviewed_restamps,
) -> None:
    # chronicle#117: the feed's ty2023 tips amount is the TY2020 workbook
    # cell stamped 2023. Its raw key names the 2020 artifact, so it must age
    # exactly as its honest ty2020 twin does (differential), not from 2023.
    restamped = compile_us_fiscal_target_registry(
        _w2_tips_chain_facts(tips_year=2023, raw_r2_key=_W2_RAW_R2_KEY),
        target_period=2024,
        age_targets=True,
    )
    honest = compile_us_fiscal_target_registry(
        _w2_tips_chain_facts(tips_year=2020, raw_r2_key=_W2_RAW_R2_KEY),
        target_period=2024,
        age_targets=True,
    )
    spec = _aged_spec_by_source_record_id(restamped, _W2_TIPS_AMOUNT.format(year=2023))
    twin = _aged_spec_by_source_record_id(honest, _W2_TIPS_AMOUNT.format(year=2020))
    assert spec.metadata["source_period"] == "2020"
    assert spec.metadata["ledger_fact_period"] == "2023"
    assert spec.metadata["source_vintage_correction"] == (
        "soi-w2-statistics-2020: stamped 2023, data year 2020"
    )
    assert spec.metadata["aging_factor_source"].startswith("chained:")
    assert spec.metadata["aging_factor"] == twin.metadata["aging_factor"]
    assert spec.value == twin.value
    assert "source_vintage_correction" not in twin.metadata

    # Without the raw key there is no evidence of the restamp, and the fact
    # ages from its stamp on the direct CBO ratio.
    unkeyed = compile_us_fiscal_target_registry(
        _w2_tips_chain_facts(tips_year=2023),
        target_period=2024,
        age_targets=True,
    )
    direct = _aged_spec_by_source_record_id(unkeyed, _W2_TIPS_AMOUNT.format(year=2023))
    assert direct.metadata["source_period"] == "2023"
    assert direct.value == pytest.approx(
        26_786_522_000 * 10_700_000_000_000 / 10_200_000_000_000
    )


def test_restamp_shadow_guard_compares_state_agi_bands_per_state_and_measure() -> None:
    """State AGI bands keep their period in the selection key and compete as
    whole vintages per state and measure (microcosm#940), so the guard compares
    them at that grain: a band vintage restamped 2024 from 2022 data shadows a
    truthful 2023 vintage of the same state and measure, whatever the bounds.
    Another state, or an unflagged row with a period-free key, is untouched."""
    from types import SimpleNamespace

    from microcosm.build.us_runtime.source_vintage import (
        RestampShadowsNewerVintageError,
        SourceVintageCorrection,
    )

    def band(state_fips: str) -> SimpleNamespace:
        return SimpleNamespace(
            metadata={
                fiscal_targets._SOI_STATE_AGI_BAND_REBASE_FLAG: "true",
                "state_fips": state_fips,
                "source_measure_id": "return_count",
            }
        )

    restamps = {"restamped": SourceVintageCorrection("restamped", "pkg", 2024, 2022)}
    restamped = (("ca", "500k_plus", "2024"), (1, 202499, "2024"), 1.0, "restamped")
    truthful = (("ca", "1m_plus", "2023"), (1, 202399, "2023"), 1.0, "truthful")
    target = (1, 202499, "2024")
    with pytest.raises(RestampShadowsNewerVintageError, match="truthful"):
        fiscal_targets._refuse_restamps_that_shadow_newer_vintages(
            [(*restamped, band("06")), (*truthful, band("06"))],
            restamps,
            target_period_key=target,
        )
    for other in (band("36"), None):
        fiscal_targets._refuse_restamps_that_shadow_newer_vintages(
            [(*restamped, band("06")), (*truthful, other)],
            restamps,
            target_period_key=target,
        )


def test_compile_refuses_a_restamp_that_would_outrank_newer_data(
    reviewed_restamps,
) -> None:
    # A truthful TY2021 tips fact would lose latest-vintage selection to the
    # TY2020 cell stamped 2023; the compile refuses rather than drop it.
    from microcosm.build.us_runtime.source_vintage import (
        RestampShadowsNewerVintageError,
    )

    newer = _dynamic_ledger_fact(
        source_record_id=_W2_TIPS_AMOUNT.format(year=2021),
        source_name="irs_soi",
        measure_id="amount",
        value=30_000_000_000,
        period_value=2021,
        layout_record_set_id="irs_soi.ty2021.form_w2_social_security_tips",
        groupby_dimension="irs_soi.form_w2_item",
        groupby_value_id="box_7_social_security_tips",
    )
    facts = [
        *_w2_tips_chain_facts(tips_year=2023, raw_r2_key=_W2_RAW_R2_KEY),
        newer,
    ]
    with pytest.raises(RestampShadowsNewerVintageError, match="ty2021"):
        compile_us_fiscal_target_registry(facts, target_period=2024, age_targets=True)
    # A truthful fact at the stamp year itself is shadowed too (the tie-break,
    # not the data, would decide), and one after the target period is not a
    # candidate at all.
    at_stamp = dict(newer, value=31_000_000_000)
    at_stamp["lineage"] = {
        "source_record_id": _W2_TIPS_AMOUNT.format(year=2023) + "_truthful"
    }
    at_stamp["period"] = {"type": "calendar_year", "value": 2023}
    for key in ("aggregate_fact_key", "semantic_fact_key", "legacy_fact_key"):
        at_stamp[key] = str(newer[key]).replace("2021", "2023truthful")
    with pytest.raises(RestampShadowsNewerVintageError, match="2023"):
        compile_us_fiscal_target_registry(
            [
                *_w2_tips_chain_facts(tips_year=2023, raw_r2_key=_W2_RAW_R2_KEY),
                at_stamp,
            ],
            target_period=2024,
            age_targets=True,
        )
    # Selection eligibility applies first: at target 2022 neither the 2023
    # restamp nor the 2023 truthful fact is a candidate.
    from microcosm.build.us_runtime.source_vintage import SourceVintageCorrection

    restamp = SourceVintageCorrection("restamped", "pkg", 2023, 2020)
    candidates = [
        (("key",), (1, 202399, "2023"), 1.0, "restamped", None),
        (("key",), (1, 202399, "2023"), 1.0, "truthful", None),
    ]
    fiscal_targets._refuse_restamps_that_shadow_newer_vintages(
        candidates,
        {"restamped": restamp},
        target_period_key=(1, 202299, "2022"),
    )
    with pytest.raises(RestampShadowsNewerVintageError, match="truthful"):
        fiscal_targets._refuse_restamps_that_shadow_newer_vintages(
            candidates,
            {"restamped": restamp},
            target_period_key=(1, 202499, "2024"),
        )

    # The honest twin at the data year is not newer data: no refusal.
    twin = dict(newer, value=26_786_522_000)
    twin["lineage"] = {"source_record_id": _W2_TIPS_AMOUNT.format(year=2020)}
    twin["period"] = {"type": "calendar_year", "value": 2020}
    twin["layout"] = dict(
        newer["layout"], record_set_id="irs_soi.ty2020.form_w2_social_security_tips"
    )
    for key in ("aggregate_fact_key", "semantic_fact_key", "legacy_fact_key"):
        twin[key] = str(newer[key]).replace("2021", "2020twin")
    compile_us_fiscal_target_registry(
        [*_w2_tips_chain_facts(tips_year=2023, raw_r2_key=_W2_RAW_R2_KEY), twin],
        target_period=2024,
        age_targets=True,
    )


def test_compile_refuses_a_restamp_in_an_aging_index_only_when_aging(
    monkeypatch,
) -> None:
    # No registered restamp sits in the chain today; force one to prove the
    # compile runs the check before aging, and skips it when not aging.
    from microcosm.build.us_runtime.source_vintage import (
        RestampedAgingIndexError,
        SourceVintageCorrection,
    )

    chain_id = "irs_soi.ty2023.table_1_4.all.wages_salaries_amount"
    monkeypatch.setattr(
        fiscal_targets,
        "source_vintage_corrections",
        lambda facts: {
            chain_id: SourceVintageCorrection(chain_id, "soi-t14-2022", 2023, 2022)
        },
    )
    facts = _w2_tips_chain_facts(tips_year=2020)
    with pytest.raises(RestampedAgingIndexError, match=chain_id):
        compile_us_fiscal_target_registry(facts, target_period=2024, age_targets=True)
    compile_us_fiscal_target_registry(
        facts,
        target_period=2024,
        age_targets=False,
        allow_unaged_dollar_targets=True,
    )


def test_compile_refuses_an_unreviewed_restamp() -> None:
    from microcosm.build.us_runtime.source_vintage import UnreviewedRestampError

    facts = _w2_tips_chain_facts(
        tips_year=2023,
        raw_r2_key=_W2_RAW_R2_KEY.replace(
            "soi-w2-statistics-2020/2020", "soi-w2-statistics-2021/2021"
        ),
    )
    with pytest.raises(UnreviewedRestampError, match="soi-w2-statistics-2021"):
        compile_us_fiscal_target_registry(facts, target_period=2024, age_targets=True)


def test_ssa_ssi_age_band_counts_bind_as_person_age_indicator_targets() -> None:
    # microcosm#470: the SSA SSI Monthly age-band recipient counts bind as
    # national indicator counts of engine ssi receipt sliced by the fact's
    # first-class age constraints; the all-ages row never binds (it would
    # duplicate the by-area all_areas_total national count).
    band_id = (
        "ssa_ssi_monthly.month2024_12.ssi_federal_payment_recipients."
        "by_age.under_18.recipient_count"
    )
    all_ages_id = (
        "ssa_ssi_monthly.month2024_12.ssi_federal_payment_recipients."
        "by_age.all_ages.recipient_count"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=band_id,
                source_name="ssa",
                measure_id="recipient_count",
                value=1_001_922,
                period_value=2024,
                layout_record_set_id=(
                    "ssa_ssi_monthly.month2024_12.ssi_federal_payment_recipients.by_age"
                ),
                groupby_value_id="under_18",
                universe_constraints=[
                    {
                        "operator": ">=",
                        "role": "filter",
                        "unit": "years",
                        "value": 0,
                        "variable": "age",
                    },
                    {
                        "operator": "<",
                        "role": "filter",
                        "unit": "years",
                        "value": 18,
                        "variable": "age",
                    },
                ],
            ),
            _dynamic_ledger_fact(
                source_record_id=all_ages_id,
                source_name="ssa",
                measure_id="recipient_count",
                value=7_289_843,
                period_value=2024,
                layout_record_set_id=(
                    "ssa_ssi_monthly.month2024_12.ssi_federal_payment_recipients.by_age"
                ),
                groupby_value_id="all_ages",
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    spec = specs[band_id]
    assert spec.family == "ssa"
    assert spec.metadata["materializer"] == "policyengine_variable"
    assert spec.metadata["measure_mode"] == "indicator_sum"
    assert spec.metadata["base_variable"] == "ssi"
    assert spec.metadata["target_role"] == "ssa_ssi_age_band_recipients"
    assert spec.metadata["age_lower_bound"] == "0"
    assert spec.metadata["age_upper_bound"] == "18"
    # No dimension of the fact can shadow its age rows' Ledger stamp.
    assert spec.metadata["age_bound_stamp_source"] == "constraint_rows"
    assert spec.value == 1_001_922
    assert all_ages_id not in specs


def test_soi_itemized_deduction_targets_require_itemizing() -> None:
    medical_source_record_id = (
        "irs_soi.ty2022.historic_table_2.us.all.medical_dental_expense_returns"
    )
    real_estate_source_record_id = (
        "irs_soi.ty2022.historic_table_2.us.all.real_estate_taxes_claims"
    )
    salt_source_record_id = (
        "irs_soi.ty2022.historic_table_2.us.all.limited_state_local_taxes_returns"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=medical_source_record_id,
                source_name="irs_soi",
                measure_id="medical_dental_expense_returns",
                value=3_895_410,
                period_value=2022,
                dimensions={"income_range": "all", "filing_status": "all"},
                layout_record_set_id="irs_soi.ty2022.historic_table_2.us",
                groupby_dimension="us:statutes/26/62#adjusted_gross_income",
                groupby_value_id="all",
            ),
            _dynamic_ledger_fact(
                source_record_id=real_estate_source_record_id,
                source_name="irs_soi",
                measure_id="real_estate_taxes_claims",
                value=14_258_420,
                period_value=2022,
                dimensions={"income_range": "all", "filing_status": "all"},
                layout_record_set_id="irs_soi.ty2022.historic_table_2.us",
                groupby_dimension="us:statutes/26/62#adjusted_gross_income",
                groupby_value_id="all",
            ),
            _dynamic_ledger_fact(
                source_record_id=salt_source_record_id,
                source_name="irs_soi",
                measure_id="limited_state_local_taxes_returns",
                value=14_872_910,
                period_value=2022,
                dimensions={"income_range": "all", "filing_status": "all"},
                layout_record_set_id="irs_soi.ty2022.historic_table_2.us",
                groupby_dimension="us:statutes/26/62#adjusted_gross_income",
                groupby_value_id="all",
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    medical_spec = specs[medical_source_record_id]
    assert medical_spec.family == "irs_soi"
    assert medical_spec.metadata["variable"] == "medical_expense_deduction"
    assert medical_spec.metadata["measure_mode"] == "indicator_sum"
    assert medical_spec.metadata["itemized_only"] == "true"
    real_estate_spec = specs[real_estate_source_record_id]
    assert real_estate_spec.family == "irs_soi"
    assert real_estate_spec.metadata["variable"] == "real_estate_taxes"
    assert real_estate_spec.metadata["measure_mode"] == "indicator_sum"
    assert real_estate_spec.metadata["itemized_only"] == "true"
    salt_spec = specs[salt_source_record_id]
    assert salt_spec.family == "irs_soi"
    assert salt_spec.metadata["variable"] == "salt_deduction"
    assert salt_spec.metadata["measure_mode"] == "indicator_sum"
    assert salt_spec.metadata["itemized_only"] == "true"


def test_soi_itemized_return_counts_bind_itemizers_with_deductions() -> None:
    """The returns with itemized deductions (microcosm#1731): Historic Table 2
    and the district file give them as column N04470, over all returns, and
    Publication 1304 Table 2.1 as its number of returns, over returns with
    itemized deductions. Each row counts the tax units that itemize with
    positive itemized deductions: the variable implies the itemizer mask, and
    so does the Table 2.1 universe."""

    rows = {
        "irs_soi.ty2023.historic_table_2.us.all.itemized_deductions_returns": (
            "itemized_deductions_returns",
            "irs_soi.ty2023.historic_table_2.us",
            14_940_520,
            "all_returns",
        ),
        "irs_soi.ty2023.table_2_1.itemized_all_returns.all.itemized_return_count": (
            "itemized_return_count",
            "irs_soi.ty2023.table_2_1.itemized_all_returns",
            15_106_257,
            "itemized_returns",
        ),
    }
    for source_record_id, (measure_id, record_set_id, value, universe) in rows.items():
        registry = compile_us_fiscal_target_registry(
            [
                *packaged_reference_facts(),
                _dynamic_ledger_fact(
                    source_record_id=source_record_id,
                    source_name="irs_soi",
                    measure_id=measure_id,
                    value=value,
                    period_value=2023,
                    dimensions={"income_range": "all", "filing_status": "all"},
                    layout_record_set_id=record_set_id,
                ),
            ],
            allow_unaged_dollar_targets=True,
        )
        spec = {spec.name: spec for spec in registry.specs}[source_record_id]
        assert spec.family == "irs_soi"
        assert spec.metadata["source_variable"] == (
            "itemized_taxable_income_deductions"
        )
        assert spec.metadata["measure_mode"] == "indicator_sum"
        assert spec.metadata["itemized_only"] == "true"
        assert spec.metadata["soi_return_universe"] == universe


def test_soi_table_2_1_mortgage_targets_bind_capped_deductible_concept() -> None:
    # microcosm#511: SOI Table 2.1 "Home mortgage interest" is the amount
    # DEDUCTED on Schedule A -- post the section 163(h)(3) acquisition-debt
    # caps -- so both mortgage measures must bind the engine's capped
    # tax-unit concept, not the gross home_mortgage_interest export input
    # (on certified O-1 the gross column ran +29.5% while the capped concept
    # ran +15.0% against the same aged fact).
    amount_source_record_id = (
        "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
        "home_mortgage_interest_amount"
    )
    returns_source_record_id = (
        "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
        "home_mortgage_interest_returns"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=amount_source_record_id,
                source_name="irs_soi",
                measure_id="home_mortgage_interest_amount",
                value=171_364_787_000,
                period_value=2023,
                dimensions={"income_range": "all", "filing_status": "all"},
                layout_record_set_id=("irs_soi.ty2023.table_2_1.itemized_all_returns"),
            ),
            _dynamic_ledger_fact(
                source_record_id=returns_source_record_id,
                source_name="irs_soi",
                measure_id="home_mortgage_interest_returns",
                value=11_644_348,
                period_value=2023,
                dimensions={"income_range": "all", "filing_status": "all"},
                layout_record_set_id=("irs_soi.ty2023.table_2_1.itemized_all_returns"),
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    amount_spec = specs[amount_source_record_id]
    assert amount_spec.family == "irs_soi"
    assert amount_spec.metadata["variable"] == "deductible_mortgage_interest"
    assert (
        amount_spec.metadata["base_variable"] == "deductible_mortgage_interest_tax_unit"
    )
    assert amount_spec.metadata["measure_mode"] == "sum"
    assert amount_spec.metadata["itemized_only"] == "true"
    returns_spec = specs[returns_source_record_id]
    assert returns_spec.family == "irs_soi"
    assert returns_spec.metadata["variable"] == "deductible_mortgage_interest"
    assert (
        returns_spec.metadata["base_variable"]
        == "deductible_mortgage_interest_tax_unit"
    )
    assert returns_spec.metadata["measure_mode"] == "indicator_sum"
    assert returns_spec.metadata["itemized_only"] == "true"


def test_soi_direct_deduction_amount_targets_expose_model_variables() -> None:
    """Each SOI deduction row binds its model variable. The Historic Table 2
    US row of itemized deductions and the Table 2.1 total bind one column
    (itemized deductions over the returns that itemize): at one period with
    two values the compile refuses them (microcosm#1760), so each file
    compiles on its own here."""

    facts = [
        _dynamic_ledger_fact(
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.us.all.itemized_deductions_amount"
            ),
            source_name="irs_soi",
            measure_id="itemized_deductions_amount",
            value=1_000_000_000_000,
            period_value=2022,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id="irs_soi.ty2022.historic_table_2.us",
        ),
        _dynamic_ledger_fact(
            source_record_id=(
                "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
                "total_itemized_deductions_amount"
            ),
            source_name="irs_soi",
            measure_id="total_itemized_deductions_amount",
            value=1_050_000_000_000,
            period_value=2023,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id="irs_soi.ty2023.table_2_1.itemized_all_returns",
        ),
        _dynamic_ledger_fact(
            source_record_id=(
                "irs_soi.ty2023.table_2_1.itemized_all_returns.all.charitable_amount"
            ),
            source_name="irs_soi",
            measure_id="charitable_amount",
            value=220_000_000_000,
            period_value=2023,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id="irs_soi.ty2023.table_2_1.itemized_all_returns",
        ),
        _dynamic_ledger_fact(
            source_record_id=(
                "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
                "interest_paid_deduction_amount"
            ),
            source_name="irs_soi",
            measure_id="interest_paid_deduction_amount",
            value=200_000_000_000,
            period_value=2023,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id="irs_soi.ty2023.table_2_1.itemized_all_returns",
        ),
        _dynamic_ledger_fact(
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.us.all."
                "limited_state_local_taxes_amount"
            ),
            source_name="irs_soi",
            measure_id="limited_state_local_taxes_amount",
            value=120_000_000_000,
            period_value=2022,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id="irs_soi.ty2022.historic_table_2.us",
        ),
        _dynamic_ledger_fact(
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.us.all.medical_dental_expense_amount"
            ),
            source_name="irs_soi",
            measure_id="medical_dental_expense_amount",
            value=80_000_000_000,
            period_value=2022,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id="irs_soi.ty2022.historic_table_2.us",
        ),
    ]

    specs = {}
    for record_set in (".historic_table_2.", ".table_2_1."):
        registry = compile_us_fiscal_target_registry(
            [
                *packaged_reference_facts(),
                *(
                    fact
                    for fact in facts
                    if record_set in fact["lineage"]["source_record_id"]
                ),
            ],
            allow_unaged_dollar_targets=True,
        )
        specs.update({spec.name: spec for spec in registry.specs})
    expected = {
        "irs_soi.ty2022.historic_table_2.us.all.itemized_deductions_amount": (
            "itemized_taxable_income_deductions",
            "itemized_deduction_total",
            "true",
        ),
        (
            "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
            "total_itemized_deductions_amount"
        ): (
            "itemized_taxable_income_deductions",
            "itemized_deduction_total",
            "true",
        ),
        "irs_soi.ty2023.table_2_1.itemized_all_returns.all.charitable_amount": (
            "charitable_deduction",
            "charitable_deduction_total",
            "true",
        ),
        (
            "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
            "interest_paid_deduction_amount"
        ): (
            "interest_deduction",
            "interest_deduction_total",
            "true",
        ),
        ("irs_soi.ty2022.historic_table_2.us.all.limited_state_local_taxes_amount"): (
            "salt_deduction",
            "salt_deduction_total",
            "true",
        ),
        ("irs_soi.ty2022.historic_table_2.us.all.medical_dental_expense_amount"): (
            "medical_expense_deduction",
            "medical_expense_deduction_total",
            "true",
        ),
    }
    for source_record_id, (variable, role, itemized_only) in expected.items():
        spec = specs[source_record_id]
        assert spec.family == "irs_soi"
        assert spec.metadata["variable"] == variable
        assert spec.metadata["base_variable"] == variable
        assert spec.metadata["measure_mode"] == "sum"
        assert spec.metadata["target_role"] == role
        if itemized_only is None:
            assert "itemized_only" not in spec.metadata
        else:
            assert spec.metadata["itemized_only"] == itemized_only


def test_soi_itemized_return_universe_sets_itemized_filter_for_income_targets() -> None:
    facts = [
        *packaged_reference_facts(),
        _dynamic_ledger_fact(
            source_record_id=(
                "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
                "taxable_interest_amount"
            ),
            source_name="irs_soi",
            measure_id="taxable_interest_amount",
            value=165_000_000_000,
            period_value=2023,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id="irs_soi.ty2023.table_2_1.itemized_all_returns",
        ),
        _dynamic_ledger_fact(
            source_record_id=(
                "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
                "taxable_interest_returns"
            ),
            source_name="irs_soi",
            measure_id="taxable_interest_returns",
            value=9_500_000,
            period_value=2023,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id="irs_soi.ty2023.table_2_1.itemized_all_returns",
        ),
        _dynamic_ledger_fact(
            source_record_id=(
                "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
                "ordinary_dividends_amount"
            ),
            source_name="irs_soi",
            measure_id="ordinary_dividends_amount",
            value=270_000_000_000,
            period_value=2023,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id="irs_soi.ty2023.table_2_1.itemized_all_returns",
        ),
        _dynamic_ledger_fact(
            source_record_id=(
                "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
                "adjusted_gross_income"
            ),
            source_name="irs_soi",
            measure_id="adjusted_gross_income",
            value=7_000_000_000_000,
            period_value=2023,
            dimensions={"income_range": "all", "filing_status": "all"},
            layout_record_set_id="irs_soi.ty2023.table_2_1.itemized_all_returns",
        ),
    ]

    registry = compile_us_fiscal_target_registry(
        facts, allow_unaged_dollar_targets=True
    )

    specs = {spec.name: spec for spec in registry.specs}
    for fact in facts:
        source_record_id = fact["lineage"]["source_record_id"]
        if source_record_id.startswith("irs_soi.ty2023.table_2_1"):
            assert specs[source_record_id].metadata["itemized_only"] == "true"


def test_soi_qbi_historic_table_2_measures_bind_the_qbi_variable() -> None:
    """Historic Table 2 names the QBI deduction qbi_amount/qbi_claims; since the
    feed re-pin they bind the variable of the district file's QBI ids, so the
    Historic Table 2 state row can be the parent of the district rows
    (microcosm#1760)."""
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id="irs_soi.ty2022.historic_table_2.us.all.qbi_amount",
                source_name="irs_soi",
                measure_id="qbi_amount",
                value=31_000_000_000,
                period_value=2022,
                dimensions={"income_range": "all", "filing_status": "all"},
                layout_record_set_id="irs_soi.ty2022.historic_table_2.us",
            ),
            _dynamic_ledger_fact(
                source_record_id="irs_soi.ty2022.historic_table_2.us.all.qbi_claims",
                source_name="irs_soi",
                measure_id="qbi_claims",
                value=3_700_000,
                period_value=2022,
                dimensions={"income_range": "all", "filing_status": "all"},
                layout_record_set_id="irs_soi.ty2022.historic_table_2.us",
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    by_name = {spec.name: spec for spec in registry.specs}
    for name, mode in (
        ("irs_soi.ty2022.historic_table_2.us.all.qbi_amount", "sum"),
        ("irs_soi.ty2022.historic_table_2.us.all.qbi_claims", "indicator_sum"),
    ):
        spec = by_name[name]
        assert spec.metadata["source_variable"] == "qualified_business_income_deduction"
        assert spec.metadata["measure_mode"] == mode


def test__given_stale_soi_eitc_agi_bucket__then_it_is_not_a_hard_target() -> None:
    source_record_id = (
        "irs_soi.ty2022.table_2_5.eitc_by_agi_children.one_qualifying_child."
        "50k_plus.eitc_total"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=source_record_id,
                source_name="irs_soi",
                measure_id="eitc_total",
                value=0,
                period_value=2022,
                dimensions={"income_range": "50k_plus", "filing_status": "all"},
                universe_constraints=[
                    {
                        "variable": "adjusted_gross_income",
                        "operator": ">=",
                        "value": 50_000,
                    },
                ],
                layout_record_set_id=(
                    "irs_soi.ty2022.table_2_5.eitc_by_agi_children.one_qualifying_child"
                ),
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    assert source_record_id not in specs


def test_soi_alias_targets_expose_policyengine_base_variable() -> None:
    source_record_id = (
        "irs_soi.ty2022.historic_table_2.us.all.ordinary_dividends_amount"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=source_record_id,
                source_name="irs_soi",
                measure_id="ordinary_dividends_amount",
                value=300_000_000_000,
                period_value=2022,
                dimensions={"income_range": "all", "filing_status": "all"},
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    spec = specs[source_record_id]
    assert spec.family == "irs_soi"
    assert spec.metadata["variable"] == "ordinary_dividend_income"
    assert spec.metadata["source_variable"] == "ordinary_dividends"
    assert spec.metadata["base_variables"] == (
        "qualified_dividend_income,non_qualified_dividend_income"
    )
    assert "base_variable" not in spec.metadata
    assert spec.metadata["measure_mode"] == "sum"


def test_cbo_net_business_income_uses_source_aligned_policyengine_variable() -> None:
    source_record_id = (
        "cbo.cy2024.income_by_source.net_business_income.projected_amount"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=source_record_id,
                source_name="cbo",
                measure_id="projected_amount",
                groupby_dimension="income_source",
                groupby_value_id="net_business_income",
                value=1_700_000_000_000,
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs}
    spec = specs[source_record_id]
    assert spec.family == "cbo"
    assert spec.metadata["target_role"] == "cbo_net_business_income"
    assert spec.metadata["base_variable"] == "cbo_net_business_income"
    assert spec.metadata["measure_mode"] == "sum"


def test_soi_return_count_targets_expose_count_mode_without_base_variable() -> None:
    source_record_id = "irs_soi.ty2022.historic_table_2.us.all.return_count"
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=source_record_id,
                source_name="irs_soi",
                measure_id="return_count",
                value=160_000_000,
                period_value=2022,
                dimensions={"income_range": "all", "filing_status": "all"},
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    spec = specs[source_record_id]
    assert spec.family == "irs_soi"
    assert spec.metadata["variable"] == "count"
    assert "count" not in spec.metadata
    assert spec.metadata["measure_mode"] == "indicator_sum"
    assert "base_variable" not in spec.metadata
    assert "base_variables" not in spec.metadata


_MEDICARE_PART_B_PREMIUM_RECORD_ID = (
    "cms_medicare.cy2024.part_b_premium_income.premiums_from_enrollees.actual_amount"
)
_MEDICARE_PART_B_PREMIUM_KEY = (
    "cms_medicare",
    "actual_amount",
    "premiums_from_enrollees",
)


def _compiled_medicare_part_b_premium_spec():
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=_MEDICARE_PART_B_PREMIUM_RECORD_ID,
                source_name="cms_medicare",
                measure_id="actual_amount",
                groupby_value_id="premiums_from_enrollees",
                value=139_837_000_000,
            ),
        ],
        allow_unaged_dollar_targets=True,
    )
    specs = {spec.name: spec for spec in registry.specs}
    return specs[_MEDICARE_PART_B_PREMIUM_RECORD_ID]


def test_medicare_part_b_premium_reference_uses_enrolled_gross_premium() -> None:
    """CMS premiums from enrollees bind the enrollment-gated gross premium.

    ``gross_medicare_part_b_premium`` is defined for ``is_medicare_eligible``
    and so also charges eligible non-enrollees (microcosm#1206).
    """

    spec = _compiled_medicare_part_b_premium_spec()
    assert spec.family == "cms_medicare"
    assert spec.value == 139_837_000_000
    assert spec.metadata["target_role"] == "medicare_part_b_premium_total"
    assert spec.metadata["base_variable"] == (
        "gross_medicare_part_b_premium_if_enrolled"
    )
    assert spec.metadata["source_measure_id"] == "actual_amount"
    assert spec.metadata["measure_mode"] == "sum"
    assert "calibration_role" not in spec.metadata


def test_medicare_part_b_premium_remap_changes_only_the_bound_variable(
    monkeypatch,
) -> None:
    """Differential invariant for microcosm#1206's remap.

    Compiling the same ledger fact under the pre-#1206 mapping and the
    current one yields the same target (name, value, period, entity,
    family, sign, hierarchy and every metadata key) except the bound
    variable. The value the calibration matches is the fact's value both
    times.
    """

    current = _compiled_medicare_part_b_premium_spec()
    base_variable, family, metadata = fiscal_targets.DIRECT_LEDGER_TARGETS[
        _MEDICARE_PART_B_PREMIUM_KEY
    ]
    assert base_variable == "gross_medicare_part_b_premium_if_enrolled"
    monkeypatch.setitem(
        fiscal_targets.DIRECT_LEDGER_TARGETS,
        _MEDICARE_PART_B_PREMIUM_KEY,
        ("gross_medicare_part_b_premium", family, metadata),
    )
    previous = _compiled_medicare_part_b_premium_spec()

    assert previous.metadata["base_variable"] == "gross_medicare_part_b_premium"
    current_metadata = dict(current.metadata)
    previous_metadata = dict(previous.metadata)
    assert current_metadata.pop("base_variable") != previous_metadata.pop(
        "base_variable"
    )
    assert current_metadata == previous_metadata
    assert dataclasses.replace(current, metadata={}) == dataclasses.replace(
        previous, metadata={}
    )


def test_census_pep_population_age_facts_compile_to_count_targets() -> None:
    national_source_record_id = (
        "census_pep.cy2024.national_resident_population_age.0_to_4.population"
    )
    state_source_record_id = (
        "census_pep.v2024.cy2024.state_resident_population.06.5_to_9.population"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=national_source_record_id,
                source_name="census_pep",
                measure_id="population",
                value=18_000_000,
                groupby_value_id="0_to_4",
                universe_constraints=[
                    {"variable": "age", "operator": ">=", "value": 0},
                    {"variable": "age", "operator": "<", "value": 5},
                ],
            ),
            _dynamic_ledger_fact(
                source_record_id=state_source_record_id,
                source_name="census_pep",
                measure_id="population",
                value=2_000_000,
                geography_level="state",
                geography_id="0400000US06",
                groupby_value_id="5_to_9",
                universe_constraints=[
                    {"variable": "age", "operator": ">=", "value": 5},
                    {"variable": "age", "operator": "<", "value": 10},
                ],
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    national = specs[national_source_record_id]
    assert national.family == "census_population"
    assert national.metadata["materializer"] == "population_age"
    assert national.metadata["target_role"] == "population_age"
    assert national.metadata["measure_mode"] == "indicator_sum"
    assert national.metadata["geography_scope"] == "national"
    assert national.metadata["age_lower_bound"] == "0"
    assert national.metadata["age_upper_bound"] == "5"
    assert national.metadata["age_bound_stamp_source"] == "constraint_rows"
    assert national.value == 18_000_000

    state = specs[state_source_record_id]
    assert state.family == "census_population"
    assert state.metadata["geography_scope"] == "state"
    assert state.metadata["state_fips"] == "06"
    assert state.metadata["age_lower_bound"] == "5"
    assert state.metadata["age_upper_bound"] == "10"
    assert state.value == 2_000_000


def test_census_pep_population_age_targets_use_latest_source_period() -> None:
    older_source_record_id = (
        "census_pep.cy2023.national_resident_population_age.0_to_4.population"
    )
    latest_source_record_id = (
        "census_pep.cy2024.national_resident_population_age.0_to_4.population"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=older_source_record_id,
                source_name="census_pep",
                measure_id="population",
                value=17_000_000,
                period_value=2023,
                groupby_value_id="0_to_4",
                universe_constraints=[
                    {"variable": "age", "operator": ">=", "value": 0},
                    {"variable": "age", "operator": "<", "value": 5},
                ],
            ),
            _dynamic_ledger_fact(
                source_record_id=latest_source_record_id,
                source_name="census_pep",
                measure_id="population",
                value=18_000_000,
                period_value=2024,
                groupby_value_id="0_to_4",
                universe_constraints=[
                    {"variable": "age", "operator": ">=", "value": 0},
                    {"variable": "age", "operator": "<", "value": 5},
                ],
            ),
        ],
        target_period=2024,
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    assert older_source_record_id not in specs
    assert specs[latest_source_record_id].value == 18_000_000


def test_census_pep_all_age_population_fact_is_not_age_distribution_target() -> None:
    all_age_source_record_id = (
        "census_pep.cy2024.national_resident_population_age.all.population"
    )
    registry = compile_us_fiscal_target_registry(
        [
            *packaged_reference_facts(),
            _dynamic_ledger_fact(
                source_record_id=all_age_source_record_id,
                source_name="census_pep",
                measure_id="population",
                value=335_000_000,
                groupby_value_id="all",
            ),
        ],
        allow_unaged_dollar_targets=True,
    )

    specs = {spec.name: spec for spec in registry.specs}
    assert all_age_source_record_id not in specs


def test_us_fiscal_requirements_include_reference_program_and_tax_controls() -> None:
    ids = {req.requirement_id for req in US_FISCAL_TARGET_COVERAGE_REQUIREMENTS}
    assert "federal_income_tax_total" in ids
    assert "social_security_total" in ids
    assert "ssi_total" in ids
    assert "snap_total" in ids
    assert "unemployment_compensation_total" in ids
    assert "ssa_social_security_components" in ids
    assert "eitc_total" in ids
    assert "refundable_ctc_total" in ids
    assert "ctc_total" in ids
    assert "aca_marketplace" in ids
    assert "medicaid_spending" not in ids
    assert "medicaid_enrollment" in ids
    assert "medicaid_chip_enrollment" in ids
    assert "chip_enrollment" in ids
    assert "irs_agi_distribution" in ids
    assert "state_income_tax" in ids
    assert "population_age_national" in ids
    assert "population_age_state" in ids
    assert REFERENCE_DEDUCTION_TARGET_ROLES <= ids
    for spec in US_JCT_TAX_EXPENDITURE_REFORMS:
        assert f"jct_tax_expenditure:{spec.neutralized_variable}" in ids


def test_structured_income_tax_positive_does_not_satisfy_total_tax() -> None:
    current_like_targets = [
        {
            "name": "nation/cbo/income_tax_positive",
            "measure": "income_tax",
        },
        *complete_agi_distribution_rows(),
        *complete_income_source_rows(),
        *complete_deduction_amount_rows(),
        *complete_program_rows(),
        *complete_state_income_tax_rows(45),
        *complete_snap_state_rows(),
        *complete_population_age_rows(),
        *complete_jct_rows(),
    ]
    result = target_profile_coverage_gate(
        current_like_targets,
        US_FISCAL_TARGET_COVERAGE_REQUIREMENTS,
    )
    assert not result.passed
    assert any("federal_income_tax_total" in failure for failure in result.failures)


def test_soi_income_tax_liability_satisfies_total_tax() -> None:
    targets = [
        {
            "name": "irs_soi.cy2024.table_1_1.income_tax_liability_amount",
            "measure": "income_tax",
            "family": "irs_soi",
            "metadata": {"target_role": "federal_income_tax_total"},
        },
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
    result = target_profile_coverage_gate(
        targets,
        US_FISCAL_TARGET_COVERAGE_REQUIREMENTS,
    )
    assert result.passed


def test_interest_distribution_requirement_rejects_only_broad_state_totals() -> None:
    requirement = next(
        req
        for req in US_FISCAL_TARGET_COVERAGE_REQUIREMENTS
        if req.requirement_id == "irs_interest_distribution"
    )
    state_total_targets = [
        {
            "name": f"irs_soi.ty2024.state_2022.state_{i}.all.taxable_interest_amount",
            "measure": (
                f"irs_soi.ty2024.state_2022.state_{i}.all.taxable_interest_amount"
            ),
            "family": "irs_soi",
            "metadata": {
                "source_measure_id": "taxable_interest_amount",
                "target_role": "soi_fiscal_distribution",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
            },
        }
        for i in range(52)
    ]

    result = target_profile_coverage_gate(state_total_targets, [requirement])

    assert not result.passed
    assert any("irs_interest_distribution" in failure for failure in result.failures)


def test_jct_target_name_without_simple_reform_metadata_fails() -> None:
    targets = [
        federal_income_tax_total_row(),
        *complete_agi_distribution_rows(),
        *complete_income_source_rows(),
        *complete_deduction_amount_rows(),
        *complete_program_rows(),
        *complete_state_income_tax_rows(45),
        *complete_snap_state_rows(),
        *complete_population_age_rows(),
        *(spec.target_name for spec in US_JCT_TAX_EXPENDITURE_REFORMS),
    ]
    result = target_profile_coverage_gate(
        targets,
        US_FISCAL_TARGET_COVERAGE_REQUIREMENTS,
    )
    assert not result.passed
    for spec in US_JCT_TAX_EXPENDITURE_REFORMS:
        assert any(
            f"jct_tax_expenditure:{spec.neutralized_variable}" in failure
            for failure in result.failures
        )


def test_jct_revenue_loss_targets_do_not_satisfy_deduction_amount_controls() -> None:
    targets = [
        federal_income_tax_total_row(),
        *complete_agi_distribution_rows(),
        *complete_income_source_rows(),
        *complete_program_rows(),
        *complete_state_income_tax_rows(45),
        *complete_snap_state_rows(),
        *complete_population_age_rows(),
        *complete_jct_rows(),
    ]

    result = target_profile_coverage_gate(
        targets,
        US_FISCAL_TARGET_COVERAGE_REQUIREMENTS,
    )

    assert not result.passed
    for role in REFERENCE_DEDUCTION_TARGET_ROLES:
        assert any(role in failure for failure in result.failures)


def test_state_income_tax_needs_actual_state_surface_not_federal_row() -> None:
    targets = [
        federal_income_tax_total_row(),
        *complete_agi_distribution_rows(),
        *complete_income_source_rows(),
        *complete_deduction_amount_rows(),
        *complete_program_rows(),
        *complete_state_income_tax_rows(43),
        *complete_population_age_rows(),
        *complete_jct_rows(),
    ]
    result = target_profile_coverage_gate(
        targets,
        US_FISCAL_TARGET_COVERAGE_REQUIREMENTS,
    )
    assert not result.passed
    assert any("state_income_tax" in failure for failure in result.failures)


def test_medicaid_chip_requirement_needs_combined_enrollment_role() -> None:
    targets = [
        federal_income_tax_total_row(),
        *complete_agi_distribution_rows(),
        *complete_income_source_rows(),
        *complete_deduction_amount_rows(),
        *[
            row
            for row in complete_program_rows()
            if row["metadata"]["target_role"] != "medicaid_chip_enrollment"
        ],
        *complete_state_income_tax_rows(45),
        *complete_snap_state_rows(),
        *complete_population_age_rows(),
        *complete_jct_rows(),
    ]

    result = target_profile_coverage_gate(
        targets,
        US_FISCAL_TARGET_COVERAGE_REQUIREMENTS,
    )

    assert not result.passed
    assert any("medicaid_chip_enrollment" in failure for failure in result.failures)


def test_medicaid_requirement_needs_enrollment_role() -> None:
    base_targets = [
        federal_income_tax_total_row(),
        *complete_agi_distribution_rows(),
        *complete_income_source_rows(),
        *complete_deduction_amount_rows(),
        *complete_state_income_tax_rows(45),
        *complete_snap_state_rows(),
        *complete_population_age_rows(),
        *complete_jct_rows(),
    ]
    program_rows = complete_program_rows()

    without_enrollment = [
        *base_targets,
        *[
            row
            for row in program_rows
            if row["metadata"]["target_role"] != "medicaid_enrollment"
        ],
    ]
    enrollment_result = target_profile_coverage_gate(
        without_enrollment,
        US_FISCAL_TARGET_COVERAGE_REQUIREMENTS,
    )
    assert not enrollment_result.passed
    assert any(
        "medicaid_enrollment" in failure for failure in enrollment_result.failures
    )


def test_chip_requirement_needs_direct_chip_role() -> None:
    targets = [
        federal_income_tax_total_row(),
        *complete_agi_distribution_rows(),
        *complete_income_source_rows(),
        *complete_deduction_amount_rows(),
        *[
            row
            for row in complete_program_rows()
            if row["metadata"]["target_role"] != "chip_enrollment"
        ],
        *complete_state_income_tax_rows(45),
        *complete_snap_state_rows(),
        *complete_population_age_rows(),
        *complete_jct_rows(),
    ]

    result = target_profile_coverage_gate(
        targets,
        US_FISCAL_TARGET_COVERAGE_REQUIREMENTS,
    )

    assert not result.passed
    assert any("chip_enrollment" in failure for failure in result.failures)


def test_population_age_requirement_needs_complete_national_age_surface() -> None:
    targets = [
        *complete_coverage_targets(),
    ]
    missing_one_national_age = [
        row
        for row in targets
        if row["name"]
        != "census_pep.cy2024.national_resident_population_age.0_to_4.population"
    ]

    result = target_profile_coverage_gate(
        missing_one_national_age,
        US_FISCAL_TARGET_COVERAGE_REQUIREMENTS,
    )

    assert not result.passed
    assert any("population_age_national" in failure for failure in result.failures)


def test_population_age_requirement_needs_complete_state_age_surface() -> None:
    targets = [
        *complete_coverage_targets(),
    ]
    missing_one_state = [
        row
        for row in targets
        if not str(row["name"]).startswith(
            "census_pep.v2024.cy2024.state_resident_population.01."
        )
    ]

    result = target_profile_coverage_gate(
        missing_one_state,
        US_FISCAL_TARGET_COVERAGE_REQUIREMENTS,
    )

    assert not result.passed
    assert any("population_age_state" in failure for failure in result.failures)


def test_macro_realism_bands_cover_issue_40_backstops() -> None:
    assert "federal_income_tax_to_gdp" in US_FISCAL_MACRO_REALISM_BANDS
    assert "agi_to_gdp" in US_FISCAL_MACRO_REALISM_BANDS
    assert "spm_below_threshold_rate" in US_FISCAL_MACRO_REALISM_BANDS


def test_scf_nonnegative_targets_gate_negative_interest() -> None:
    assert {
        "auto_loan_balance",
        "auto_loan_interest",
        "qualified_passenger_vehicle_loan_interest",
    } <= US_NONNEGATIVE_SOURCE_OUTPUTS
    columns = {name: [0.0, 0.0] for name in US_NONNEGATIVE_SOURCE_OUTPUTS}
    columns["auto_loan_interest"] = [120.0, -9.0]
    result = nonnegative_columns_gate(columns, US_NONNEGATIVE_SOURCE_OUTPUTS)
    assert not result.passed
    assert "auto_loan_interest" in result.failures[0]


@pytest.mark.parametrize(
    "income_source",
    [
        "adjusted_gross_income",
        "wages_and_salaries",
        "qualified_dividend_income",
        "net_capital_gain",
        "net_business_income",
    ],
)
def test_mapped_cbo_projection_preserves_assertion_and_value(income_source) -> None:
    # Real Chronicle CBO rows declare source_projection. Missing assertions in
    # this fixture previously disguised the compiler's observation-only default.
    fact = _cbo_income_source_projection_fact(2024, income_source, value=125_000)
    registry = compile_us_fiscal_target_registry(
        [*packaged_reference_facts(), fact], target_period=2024, age_targets=True
    )
    spec = _aged_spec_by_source_record_id(registry, fact["lineage"]["source_record_id"])

    assert spec.value == 125_000
    assert spec.period == 2024
    assert spec.metadata["ledger_assertion"] == "source_projection"
    assert spec.metadata["ledger_resolved_assertion"] == "source_projection"
    assert spec.metadata["ledger_assertion_policy"] == "allow_source_projection"
    assert fact["assertion"] == "source_projection"


def test_unapproved_non_cbo_projection_is_still_refused() -> None:
    fact = _dynamic_ledger_fact(
        source_record_id="usda_snap.fy2024.total_benefits",
        source_name="usda_snap",
        measure_id="total_benefits",
        value=125_000,
    )
    fact["assertion"] = "source_projection"

    with pytest.raises(ValueError, match="assertion_policy='observed_only'"):
        compile_us_fiscal_target_registry([*packaged_reference_facts(), fact])


@pytest.mark.parametrize(
    ("income_source", "measure_id"),
    [
        ("unmapped_income", "projected_amount"),
        ("adjusted_gross_income", "other_amount"),
    ],
)
def test_unmapped_cbo_projection_does_not_become_a_target(
    income_source, measure_id
) -> None:
    fact = _cbo_income_source_projection_fact(2024, income_source, value=125_000)
    fact["layout"]["measure_id"] = measure_id
    fact["observed_measure"]["source_measure_id"] = measure_id
    registry = compile_us_fiscal_target_registry([*packaged_reference_facts(), fact])

    assert fact["lineage"]["source_record_id"] not in {
        spec.metadata["ledger_source_record_id"] for spec in registry.specs
    }


def test_age_targets_defaults_off_leaves_surface_unchanged() -> None:
    facts = [
        *packaged_reference_facts(),
        _soi_income_tax_fact(2023, value=2_100_000_000_000),
        _cbo_income_source_projection_fact(
            2023, "adjusted_gross_income", value=15_350_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2025, "adjusted_gross_income", value=17_500_000_000_000
        ),
    ]

    default_registry = compile_us_fiscal_target_registry(
        facts, target_period=2025, allow_unaged_dollar_targets=True
    )
    explicit_off_registry = compile_us_fiscal_target_registry(
        facts,
        target_period=2025,
        age_targets=False,
        allow_unaged_dollar_targets=True,
    )

    # Byte-identical content: the opt-in flag is inert by default.
    assert default_registry.version == explicit_off_registry.version
    # Frozen before the aging repair, with fiscal-year JCT observations.
    assert default_registry.version == "ee7774082931"
    income_tax = _aged_spec_by_source_record_id(
        default_registry,
        "irs_soi.ty2023.table_3_3.us.all.income_tax_liability_amount",
    )
    assert income_tax.value == 2_100_000_000_000
    assert "basis" not in income_tax.metadata
    assert "aging_factor" not in income_tax.metadata


def test_age_targets_uses_matching_cbo_series_ratio() -> None:
    source_record_id = "irs_soi.ty2022.historic_table_2.us.all.wages_salaries_amount"
    facts = [
        *packaged_reference_facts(),
        _dynamic_ledger_fact(
            source_record_id=source_record_id,
            source_name="irs_soi",
            measure_id="wages_salaries_amount",
            value=9_000_000_000_000,
            period_value=2022,
            dimensions={"income_range": "all", "filing_status": "all"},
        ),
        # Wages series grows 1.20x; AGI series grows 1.25x. The wages target
        # must use its own series, not the AGI default.
        _cbo_income_source_projection_fact(
            2022, "wages_and_salaries", value=9_500_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2025, "wages_and_salaries", value=11_400_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2022, "adjusted_gross_income", value=14_000_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2025, "adjusted_gross_income", value=17_500_000_000_000
        ),
    ]

    registry = compile_us_fiscal_target_registry(
        facts,
        target_period=2025,
        age_targets=True,
        allow_unaged_dollar_targets=True,
    )

    spec = _aged_spec_by_source_record_id(registry, source_record_id)
    assert spec.metadata["basis"] == "projection"
    assert spec.metadata["source_period"] == "2022"
    assert spec.metadata["aged_to"] == "2025"
    assert float(spec.metadata["aging_factor"]) == 1.2
    assert spec.metadata["aging_factor_source"] == (
        "cbo.revenue_projection.ty2025.income_by_source."
        "wages_and_salaries.projected_amount"
    )
    assert abs(spec.value - 9_000_000_000_000 * 1.2) < 1.0


def test_age_targets_falls_back_to_cbo_agi_growth_ratio() -> None:
    # The income-tax-liability total has no source-aligned CBO income series,
    # so it takes the CBO AGI default growth ratio (priority b).
    source_record_id = "irs_soi.ty2023.table_3_3.us.all.income_tax_liability_amount"
    facts = [
        *packaged_reference_facts(),
        _soi_income_tax_fact(2023, value=2_100_000_000_000),
        _cbo_income_source_projection_fact(
            2023, "adjusted_gross_income", value=15_350_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2025, "adjusted_gross_income", value=17_500_000_000_000
        ),
    ]

    registry = compile_us_fiscal_target_registry(
        facts,
        target_period=2025,
        age_targets=True,
        allow_unaged_dollar_targets=True,
    )

    spec = _aged_spec_by_source_record_id(registry, source_record_id)
    expected_factor = 17_500_000_000_000 / 15_350_000_000_000
    assert spec.metadata["basis"] == "projection"
    assert abs(float(spec.metadata["aging_factor"]) - expected_factor) < 1e-9
    assert spec.metadata["aging_factor_source"] == (
        "cbo.revenue_projection.ty2025.income_by_source."
        "adjusted_gross_income.projected_amount"
    )
    assert abs(spec.value - 2_100_000_000_000 * expected_factor) < 1.0


def test_age_targets_falls_back_to_agi_when_series_year_missing() -> None:
    # Wages series present for the source year only; the build-year wages
    # projection is absent, so aging must fall back to the AGI series.
    source_record_id = "irs_soi.ty2022.historic_table_2.us.all.wages_salaries_amount"
    facts = [
        *packaged_reference_facts(),
        _dynamic_ledger_fact(
            source_record_id=source_record_id,
            source_name="irs_soi",
            measure_id="wages_salaries_amount",
            value=9_000_000_000_000,
            period_value=2022,
            dimensions={"income_range": "all", "filing_status": "all"},
        ),
        _cbo_income_source_projection_fact(
            2022, "wages_and_salaries", value=9_500_000_000_000
        ),
        # No ty2025 wages projection -> incomplete pair for the wages series.
        _cbo_income_source_projection_fact(
            2022, "adjusted_gross_income", value=14_000_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2025, "adjusted_gross_income", value=17_500_000_000_000
        ),
    ]

    registry = compile_us_fiscal_target_registry(
        facts,
        target_period=2025,
        age_targets=True,
        allow_unaged_dollar_targets=True,
    )

    spec = _aged_spec_by_source_record_id(registry, source_record_id)
    expected_factor = 17_500_000_000_000 / 14_000_000_000_000
    assert spec.metadata["basis"] == "projection"
    assert abs(float(spec.metadata["aging_factor"]) - expected_factor) < 1e-9
    assert "adjusted_gross_income" in spec.metadata["aging_factor_source"]


def test_age_targets_leaves_counts_raw() -> None:
    source_record_id = "irs_soi.ty2022.historic_table_2.us.all.return_count"
    facts = [
        *packaged_reference_facts(),
        _dynamic_ledger_fact(
            source_record_id=source_record_id,
            source_name="irs_soi",
            measure_id="return_count",
            value=160_000_000,
            period_value=2022,
            dimensions={"income_range": "all", "filing_status": "all"},
        ),
        _cbo_income_source_projection_fact(
            2022, "adjusted_gross_income", value=14_000_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2025, "adjusted_gross_income", value=17_500_000_000_000
        ),
    ]

    registry = compile_us_fiscal_target_registry(
        facts,
        target_period=2025,
        age_targets=True,
        allow_unaged_dollar_targets=True,
    )

    spec = _aged_spec_by_source_record_id(registry, source_record_id)
    assert spec.metadata["measure_mode"] == "indicator_sum"
    assert spec.metadata["basis"] == "fact"
    assert spec.metadata["aging_factor"] == "1"
    assert spec.metadata["aging_factor_source"] == "not_dollar_amount"
    assert spec.value == 160_000_000


def test_age_targets_records_unavailable_when_no_cbo_projection() -> None:
    # A cross-period dollar target with no CBO projection facts at all must be
    # left raw, but the un-aged state must be explicit in diagnostics
    # (the ledger#71 lesson: no silent un-aged consumption).
    source_record_id = "irs_soi.ty2023.table_3_3.us.all.income_tax_liability_amount"
    facts = [
        *packaged_reference_facts(),
        _soi_income_tax_fact(2023, value=2_100_000_000_000),
    ]

    registry = compile_us_fiscal_target_registry(
        facts,
        target_period=2025,
        age_targets=True,
        allow_unaged_dollar_targets=True,
    )

    spec = _aged_spec_by_source_record_id(registry, source_record_id)
    assert spec.metadata["basis"] == "fact"
    assert spec.metadata["source_period"] == "2023"
    assert spec.metadata["aged_to"] == "2025"
    assert spec.metadata["aging_factor"] == "1"
    assert spec.metadata["aging_factor_source"] == "unavailable"
    assert spec.value == 2_100_000_000_000


def test_age_targets_no_op_when_source_equals_build_period() -> None:
    # An SOI dollar target already at the build period is not aged even when a
    # projection pair exists; there is nothing to bridge.
    source_record_id = "irs_soi.ty2024.table_3_3.us.all.income_tax_liability_amount"
    facts = [
        *packaged_reference_facts(),
        _soi_income_tax_fact(2024, value=2_300_000_000_000),
        _cbo_income_source_projection_fact(
            2023, "adjusted_gross_income", value=15_350_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2024, "adjusted_gross_income", value=16_685_900_000_000
        ),
    ]

    registry = compile_us_fiscal_target_registry(
        facts,
        target_period=2024,
        age_targets=True,
        allow_unaged_dollar_targets=True,
    )

    spec = _aged_spec_by_source_record_id(registry, source_record_id)
    assert spec.metadata["basis"] == "fact"
    assert spec.metadata["aging_factor"] == "1"
    assert spec.metadata["aging_factor_source"] == "source_equals_build"
    assert spec.value == 2_300_000_000_000


def test_age_targets_does_not_double_age_uprated_decompositions() -> None:
    # Rows already period-aligned within-surface by the SOI/EITC uprating
    # passes carry an ``uprating_factor`` and must not be re-aged (double
    # counting). Exercise the guard directly on the aging pass with a
    # hand-built registry.
    from microcosm.build.us_runtime.target_aging import age_us_dollar_targets
    from microcosm.calibrate import TargetRegistry, TargetSpec

    already_uprated = TargetSpec(
        name="stale_slice",
        entity="household",
        measure="stale_slice",
        value=40_000_000_000,
        period=2025,
        source="irs_soi",
        family="irs_soi",
        metadata={
            "measure_mode": "sum",
            "source_period": "2022",
            "source_measure_id": "taxable_interest_amount",
            "ledger_source_record_id": "stale_slice",
            # A within-surface uprating pass already rebased this row.
            "uprating_factor": "1.07",
            "uprating_from_period": "2022",
            "uprating_to_period": "2025",
        },
    )
    registry = TargetRegistry([already_uprated], country="us")

    facts = (
        _cbo_income_source_projection_fact(
            2022, "adjusted_gross_income", value=14_000_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2025, "adjusted_gross_income", value=17_500_000_000_000
        ),
    )

    aged = age_us_dollar_targets(registry, facts, target_period=2025)
    spec = aged.specs[0]
    # Not re-aged: value preserved, basis stays "fact", factor is identity.
    # The row was uprated all the way to the build period, so aging finds
    # nothing left to chain (its effective period is uprating_to_period).
    assert spec.value == 40_000_000_000
    assert spec.metadata["uprating_factor"] == "1.07"
    assert spec.metadata["basis"] == "fact"
    assert spec.metadata["aging_factor"] == "1"
    assert spec.metadata["aging_factor_source"] == "source_equals_build"


def test_aged_targets_carry_the_alignment_model_declaration() -> None:
    # PolicyEngine/ledger#71: aged levels are PolicyEngine-computed under a
    # named, versioned model; every aged target records that declaration.
    from microcosm.build.us_runtime.target_aging import (
        AGING_MODEL_ID,
        AGING_MODEL_VERSION,
        age_us_dollar_targets,
    )
    from microcosm.calibrate import TargetRegistry, TargetSpec

    registry = TargetRegistry(
        [
            TargetSpec(
                name="soi_agi_total",
                entity="household",
                measure="agi",
                value=15_000_000_000_000,
                period=2025,
                source="irs_soi",
                family="irs_soi",
                metadata={
                    "measure_mode": "sum",
                    "source_period": "2022",
                    "source_measure_id": "adjusted_gross_income",
                    "ledger_assertion": "observation",
                },
            )
        ],
        country="us",
    )
    facts = (
        _cbo_income_source_projection_fact(
            2022, "adjusted_gross_income", value=14_000_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2025, "adjusted_gross_income", value=17_500_000_000_000
        ),
    )

    aged = age_us_dollar_targets(registry, facts, target_period=2025)
    spec = aged.specs[0]
    assert spec.metadata["basis"] == "projection"
    assert spec.metadata["alignment_model_id"] == AGING_MODEL_ID
    assert spec.metadata["alignment_model_version"] == AGING_MODEL_VERSION


def test_period_contract_raises_on_unaged_cross_period_dollars() -> None:
    # The microcosm#212 guard: an observation dollar level from TY2022 cannot
    # silently calibrate a 2025 build.
    import pytest

    from microcosm.build.us_runtime.target_aging import (
        PeriodContractError,
        enforce_period_contract,
    )
    from microcosm.calibrate import TargetRegistry, TargetSpec

    registry = TargetRegistry(
        [
            TargetSpec(
                name="soi_agi_total",
                entity="household",
                measure="agi",
                value=15_000_000_000_000,
                period=2025,
                source="irs_soi",
                family="irs_soi",
                metadata={
                    "measure_mode": "sum",
                    "source_period": "2022",
                    "ledger_assertion": "observation",
                },
            )
        ],
        country="us",
    )

    with pytest.raises(PeriodContractError) as excinfo:
        enforce_period_contract(registry, target_period=2025)
    assert "ledger#71" in str(excinfo.value)
    (violation,) = excinfo.value.violations
    assert violation.target_name == "soi_agi_total"
    assert violation.fact_period == "2022"
    assert violation.reason == "un_aged_dollar_target"


def test_period_contract_waiver_annotates_instead_of_raising() -> None:
    from microcosm.build.us_runtime.target_aging import enforce_period_contract
    from microcosm.calibrate import TargetRegistry, TargetSpec

    registry = TargetRegistry(
        [
            TargetSpec(
                name="soi_agi_total",
                entity="household",
                measure="agi",
                value=15_000_000_000_000,
                period=2025,
                source="irs_soi",
                family="irs_soi",
                metadata={
                    "measure_mode": "sum",
                    "source_period": "2022",
                    "ledger_assertion": "observation",
                },
            )
        ],
        country="us",
    )

    waived = enforce_period_contract(
        registry,
        target_period=2025,
        allow_unaged_dollar_targets=True,
    )
    spec = waived.specs[0]
    assert spec.value == 15_000_000_000_000
    assert spec.metadata["period_contract_waiver"] == "allow_unaged_dollar_targets"


def test_period_contract_passes_an_aged_registry_and_flags_unavailable() -> None:
    import pytest

    from microcosm.build.us_runtime.target_aging import (
        PeriodContractError,
        age_us_dollar_targets,
        enforce_period_contract,
    )
    from microcosm.calibrate import TargetRegistry, TargetSpec

    def _registry() -> TargetRegistry:
        return TargetRegistry(
            [
                TargetSpec(
                    name="soi_agi_total",
                    entity="household",
                    measure="agi",
                    value=15_000_000_000_000,
                    period=2025,
                    source="irs_soi",
                    family="irs_soi",
                    metadata={
                        "measure_mode": "sum",
                        "source_period": "2022",
                        "source_measure_id": "adjusted_gross_income",
                        "ledger_assertion": "observation",
                    },
                )
            ],
            country="us",
        )

    facts = (
        _cbo_income_source_projection_fact(
            2022, "adjusted_gross_income", value=14_000_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2025, "adjusted_gross_income", value=17_500_000_000_000
        ),
    )
    aged = age_us_dollar_targets(_registry(), facts, target_period=2025)
    assert enforce_period_contract(aged, target_period=2025) is aged

    # Aging enabled but the projection pair is missing: the un-aged state is
    # explicit metadata, and the contract still refuses it.
    unavailable = age_us_dollar_targets(_registry(), (), target_period=2025)
    assert unavailable.specs[0].metadata["aging_factor_source"] == "unavailable"
    with pytest.raises(PeriodContractError) as excinfo:
        enforce_period_contract(unavailable, target_period=2025)
    assert excinfo.value.violations[0].reason == "aging_factor_unavailable"


def test_period_contract_skips_source_projection_backed_targets() -> None:
    # A publisher projection consumed at its published level is not an un-aged
    # observation, whatever period it describes (PolicyEngine/ledger#71).
    from microcosm.build.us_runtime.target_aging import (
        find_period_contract_violations,
    )
    from microcosm.calibrate import TargetRegistry, TargetSpec

    registry = TargetRegistry(
        [
            TargetSpec(
                name="jct_eitc_expenditure",
                entity="household",
                measure="eitc_expenditure",
                value=70_000_000_000,
                period=2024,
                source="jct",
                family="jct",
                metadata={
                    "measure_mode": "sum",
                    "ledger_fact_period": "2026",
                    "ledger_assertion": "source_projection",
                },
            )
        ],
        country="us",
    )
    assert find_period_contract_violations(registry, target_period=2024) == ()


def test_cbo_projection_rows_typed_observation_are_refused_as_factors() -> None:
    # Post-ledger#73 feeds type publisher projections; a structurally
    # CBO-projection-shaped row typed as an observation is inconsistent data
    # and must not supply growth ratios.
    from microcosm.build.us_runtime.target_aging import age_us_dollar_targets
    from microcosm.calibrate import TargetRegistry, TargetSpec

    registry = TargetRegistry(
        [
            TargetSpec(
                name="soi_agi_total",
                entity="household",
                measure="agi",
                value=15_000_000_000_000,
                period=2025,
                source="irs_soi",
                family="irs_soi",
                metadata={
                    "measure_mode": "sum",
                    "source_period": "2022",
                    "source_measure_id": "adjusted_gross_income",
                    "ledger_assertion": "observation",
                },
            )
        ],
        country="us",
    )
    facts = tuple(
        {
            **_cbo_income_source_projection_fact(
                year, "adjusted_gross_income", value=value
            ),
            "assertion": "observation",
        }
        for year, value in ((2022, 14_000_000_000_000), (2025, 17_500_000_000_000))
    )

    aged = age_us_dollar_targets(registry, facts, target_period=2025)
    spec = aged.specs[0]
    assert spec.value == 15_000_000_000_000
    assert spec.metadata["aging_factor_source"] == "unavailable"


def test_compile_enforces_the_period_contract_without_a_waiver() -> None:
    # Compile-level wiring for the microcosm#212 guard: the same surface the
    # waived tests compile above must refuse to build silently un-aged.
    import pytest

    from microcosm.build.us_runtime.target_aging import PeriodContractError

    facts = [
        *packaged_reference_facts(),
        _soi_income_tax_fact(2023, value=2_100_000_000_000),
    ]

    with pytest.raises(PeriodContractError, match="ledger#71"):
        compile_us_fiscal_target_registry(facts, target_period=2025)

    aged = compile_us_fiscal_target_registry(
        facts,
        target_period=2025,
        age_targets=True,
        allow_unaged_dollar_targets=True,
    )
    waived = [
        spec for spec in aged.specs if spec.metadata.get("period_contract_waiver")
    ]
    assert waived, "expected un-ageable rows to carry an explicit waiver"


def test_chained_aging_bridges_years_the_cbo_series_does_not_cover() -> None:
    # Factor policy (2), model v1.1: the CBO projection detail starts at
    # TY2023, so a TY2022 dollar level ages by observed national SOI growth
    # 2022->2023 chained into CBO projected growth 2023->2024. Observed
    # growth for observed years; projected growth only where nothing is
    # observed.
    import pytest as _pytest

    from microcosm.build.us_runtime.target_aging import (
        AGING_MODEL_VERSION,
        age_us_dollar_targets,
    )
    from microcosm.calibrate import TargetRegistry, TargetSpec

    registry = TargetRegistry(
        [
            TargetSpec(
                name="state_agi_al",
                entity="household",
                measure="adjusted_gross_income",
                value=500_000_000_000,
                period=2024,
                source="irs_soi",
                family="irs_soi",
                metadata={
                    "measure_mode": "sum",
                    "source_period": "2022",
                    "source_measure_id": "adjusted_gross_income",
                    "ledger_assertion": "observation",
                },
            )
        ],
        country="us",
    )
    facts = (
        _cbo_income_source_projection_fact(
            2023, "adjusted_gross_income", value=15_000_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2024, "adjusted_gross_income", value=16_500_000_000_000
        ),
        _soi_national_actual_fact(2022, value=14_000_000_000_000),
        _soi_national_actual_fact(2023, value=14_700_000_000_000),
    )

    aged = age_us_dollar_targets(registry, facts, target_period=2024)
    spec = aged.specs[0]
    expected_factor = (14_700 / 14_000) * (16_500 / 15_000)  # 1.05 * 1.10
    assert spec.metadata["basis"] == "projection"
    assert float(spec.metadata["aging_factor"]) == _pytest.approx(expected_factor)
    assert spec.metadata["aging_factor_source"].startswith(
        "chained:irs_soi.ty2023.table_1_1.all.adjusted_gross_income+"
    )
    assert spec.metadata["alignment_model_version"] == AGING_MODEL_VERSION
    assert spec.value == _pytest.approx(500_000_000_000 * expected_factor)


def test_chained_aging_requires_the_observed_bridge() -> None:
    # Without the national SOI pair the chain cannot form; the row stays raw
    # and explicit, and the period contract flags it.
    from microcosm.build.us_runtime.target_aging import age_us_dollar_targets
    from microcosm.calibrate import TargetRegistry, TargetSpec

    registry = TargetRegistry(
        [
            TargetSpec(
                name="state_agi_al",
                entity="household",
                measure="adjusted_gross_income",
                value=500_000_000_000,
                period=2024,
                source="irs_soi",
                family="irs_soi",
                metadata={
                    "measure_mode": "sum",
                    "source_period": "2022",
                    "source_measure_id": "adjusted_gross_income",
                    "ledger_assertion": "observation",
                },
            )
        ],
        country="us",
    )
    facts = (
        _cbo_income_source_projection_fact(
            2023, "adjusted_gross_income", value=15_000_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2024, "adjusted_gross_income", value=16_500_000_000_000
        ),
    )

    aged = age_us_dollar_targets(registry, facts, target_period=2024)
    spec = aged.specs[0]
    assert spec.value == 500_000_000_000
    assert spec.metadata["aging_factor_source"] == "unavailable"


def test_source_projection_targets_are_never_re_aged() -> None:
    # A publisher projection is consumed at its published level; aging it
    # would silently compound our model onto theirs. Mirrors the
    # period-contract exemption for projection-backed targets.
    from microcosm.build.us_runtime.target_aging import age_us_dollar_targets
    from microcosm.calibrate import TargetRegistry, TargetSpec

    registry = TargetRegistry(
        [
            TargetSpec(
                name="jct_projection_level",
                entity="household",
                measure="eitc_expenditure",
                value=70_000_000_000,
                period=2024,
                source="jct",
                family="jct",
                metadata={
                    "measure_mode": "sum",
                    "source_period": "2026",
                    "ledger_assertion": "source_projection",
                },
            )
        ],
        country="us",
    )
    facts = (
        _cbo_income_source_projection_fact(
            2024, "adjusted_gross_income", value=16_500_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2026, "adjusted_gross_income", value=18_000_000_000_000
        ),
    )

    aged = age_us_dollar_targets(registry, facts, target_period=2024)
    spec = aged.specs[0]
    assert spec.value == 70_000_000_000
    assert spec.metadata["basis"] == "fact"
    assert spec.metadata["aging_factor_source"] == "source_projection_level"


def test_conflicting_series_facts_fail_loudly() -> None:
    # Two facts claiming the same (series, year) with different values would
    # silently pick a growth-factor bridge; the feed must be unambiguous.
    import pytest

    from microcosm.build.us_runtime.target_aging import age_us_dollar_targets
    from microcosm.calibrate import TargetRegistry, TargetSpec

    registry = TargetRegistry(
        [
            TargetSpec(
                name="soi_agi_total",
                entity="household",
                measure="agi",
                value=1_000_000_000,
                period=2024,
                source="irs_soi",
                family="irs_soi",
                metadata={
                    "measure_mode": "sum",
                    "source_period": "2023",
                    "source_measure_id": "adjusted_gross_income",
                },
            )
        ],
        country="us",
    )
    duplicate = dict(
        _cbo_income_source_projection_fact(
            2024, "adjusted_gross_income", value=16_500_000_000_000
        )
    )
    duplicate["value"] = 17_000_000_000_000
    duplicate["lineage"] = {"source_record_id": "cbo.other_release.ty2024.agi"}
    facts = (
        _cbo_income_source_projection_fact(
            2023, "adjusted_gross_income", value=15_000_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2024, "adjusted_gross_income", value=16_500_000_000_000
        ),
        duplicate,
    )

    with pytest.raises(ValueError, match="Conflicting CBO projection facts"):
        age_us_dollar_targets(registry, facts, target_period=2024)


def test_conflicting_soi_chain_facts_fail_loudly() -> None:
    # The SOI chain bridge has the same ambiguity guard as the CBO series:
    # two national facts claiming the same (series, year) with different
    # values must fail rather than silently pick one.
    import pytest

    from microcosm.build.us_runtime.target_aging import age_us_dollar_targets
    from microcosm.calibrate import TargetRegistry, TargetSpec

    registry = TargetRegistry(
        [
            TargetSpec(
                name="state_agi_al",
                entity="household",
                measure="adjusted_gross_income",
                value=500_000_000_000,
                period=2024,
                source="irs_soi",
                family="irs_soi",
                metadata={
                    "measure_mode": "sum",
                    "source_period": "2022",
                    "source_measure_id": "adjusted_gross_income",
                },
            )
        ],
        country="us",
    )
    duplicate = dict(_soi_national_actual_fact(2023, value=14_700_000_000_000))
    duplicate["value"] = 15_000_000_000_000
    duplicate["lineage"] = {
        "source_record_id": "irs_soi.ty2023.table_1_1_revised.all.agi"
    }
    facts = (
        _cbo_income_source_projection_fact(
            2023, "adjusted_gross_income", value=15_000_000_000_000
        ),
        _cbo_income_source_projection_fact(
            2024, "adjusted_gross_income", value=16_500_000_000_000
        ),
        _soi_national_actual_fact(2022, value=14_000_000_000_000),
        _soi_national_actual_fact(2023, value=14_700_000_000_000),
        duplicate,
    )

    with pytest.raises(ValueError, match="Conflicting national SOI chain facts"):
        age_us_dollar_targets(registry, facts, target_period=2024)


# SOI Table 1.4 partnership and S corporation legs, as Chronicle publishes them
# from TY2021 (losses are positive magnitudes): measure id -> (concept, leaf,
# measure mode). microcosm#1258.
_TABLE_1_4_ENTITY_LEGS = {
    "partnership_net_income_amount": (
        "partnership_income",
        "partnership_income",
        "sum",
    ),
    "partnership_net_income_returns": (
        "partnership_income",
        "partnership_income",
        "indicator_sum",
    ),
    "partnership_net_loss_amount": ("partnership_losses", "partnership_income", "sum"),
    "partnership_net_loss_returns": (
        "partnership_losses",
        "partnership_income",
        "indicator_sum",
    ),
    "s_corporation_net_income_amount": ("s_corp_income", "s_corp_income", "sum"),
    "s_corporation_net_income_returns": (
        "s_corp_income",
        "s_corp_income",
        "indicator_sum",
    ),
    "s_corporation_net_loss_amount": ("s_corp_losses", "s_corp_income", "sum"),
    "s_corporation_net_loss_returns": (
        "s_corp_losses",
        "s_corp_income",
        "indicator_sum",
    ),
}


def test_table_1_4_entity_legs_bind_their_own_leaves() -> None:
    """Each Table 1.4 entity leg binds that entity's own line-32 leaf.

    The partnership legs read ``partnership_income`` and the S corporation
    legs ``s_corp_income``; neither reads the combined
    ``tax_unit_partnership_s_corp_income``. The ``_losses`` concepts take the
    negative-part magnitude of the same leaf.
    """

    facts = [
        *packaged_reference_facts(),
        *(
            _soi_taxable_interest_fact(
                2022,
                source_record_id=f"irs_soi.ty2022.table_1_4.all.{measure}",
                value=487_105_000_000 if measure.endswith("_amount") else 3_311_926,
                measure_id=measure,
                layout_record_set_id="irs_soi.ty2022.table_1_4",
            )
            for measure in _TABLE_1_4_ENTITY_LEGS
        ),
    ]

    registry = compile_us_fiscal_target_registry(
        facts, allow_unaged_dollar_targets=True
    )

    by_id = {spec.metadata["ledger_source_record_id"]: spec for spec in registry.specs}
    for measure, (concept, leaf, mode) in _TABLE_1_4_ENTITY_LEGS.items():
        spec = by_id[f"irs_soi.ty2022.table_1_4.all.{measure}"]
        assert spec.family == "irs_soi"
        assert spec.metadata["source_variable"] == concept, measure
        assert spec.metadata["base_variable"] == leaf, measure
        assert spec.metadata["measure_mode"] == mode, measure
    assert {
        concept: fiscal_targets.SOI_VARIABLE_MAP[concept]
        for concept, _, _ in _TABLE_1_4_ENTITY_LEGS.values()
    } == {
        "partnership_income": "partnership_income",
        "partnership_losses": "partnership_income",
        "s_corp_income": "s_corp_income",
        "s_corp_losses": "s_corp_income",
    }


@pytest.mark.parametrize(
    "year, control_year", [(2022, 2022), (2023, 2022), (2023, 2023)]
)
def test_interest_districts_share_one_compiled_national_level(year, control_year):
    measure = "taxable_interest_amount"
    table = f"irs_soi.ty{control_year}.table_1_4"
    bridge = "irs_soi.ty2023.table_4_3.all_returns_excluding_dependents"
    ht2 = f"irs_soi.ty{year}.historic_table_2"
    facts = [
        *packaged_reference_facts(),
        *_hawaii_district_file_rows(measure, 30, 60),
        _soi_taxable_interest_fact(
            year,
            source_record_id=f"{ht2}.state_broad.hi.all.{measure}",
            layout_record_set_id=f"{ht2}.state_broad.hi",
            geography_level="state",
            geography_id="0400000US15",
            value=100,
        ),
        *(
            _soi_taxable_interest_fact(
                period,
                source_record_id=f"{record_set}.all.{measure}",
                layout_record_set_id=record_set,
                value=value,
            )
            for period, record_set, value in (
                (control_year, table, 120),
                (2023, bridge, 260),
                (year, f"{ht2}.us", 100),
            )
        ),
    ]

    def compile_registry():
        return compile_us_fiscal_target_registry(
            facts,
            congressional_district_vintage_crosswalk=_HI_CROSSWALK,
            allow_unaged_dollar_targets=True,
        )

    if year == 2022:
        with pytest.raises(
            ValueError, match="a child holds a share of its parent's period"
        ):
            compile_registry()
        return
    if control_year < year:
        with pytest.raises(ValueError, match="taxable_interest_amount.*older than"):
            compile_registry()
        # Without HT2's US row even the duplicate-cell guard cannot catch
        # a state distribution left at its own level.
        facts.pop()
        with pytest.raises(ValueError, match="taxable_interest_amount.*older than"):
            compile_registry()
        return
    rows = [
        s
        for s in compile_registry().specs
        if s.metadata.get("source_measure_id") == measure
    ]
    (national,) = [s for s in rows if s.metadata["ledger_geography_level"] == "country"]
    assert national.metadata["ledger_source_record_id"] == f"{table}.all.{measure}"
    assert national.value == 120
    for level in ("state", "congressional_district"):
        children = [s for s in rows if s.metadata["ledger_geography_level"] == level]
        assert sum(s.value for s in children) == pytest.approx(national.value)
        for child in children:
            assert child.metadata["uprating_index_source_record_id"] in {
                s.metadata["ledger_source_record_id"] for s in rows
            }


def _separate_corrected_columns(facts):
    for fact in facts:
        layout = fact["layout"]
        if layout.get("source_column_id") in {"N18460", "A18460", "N85770", "A85770"}:
            layout["record_set_id"] += ".corrected"


@pytest.mark.parametrize("reverse", [False, True])
def test_separate_district_columns_keep_the_complete_accepted_sum(reverse):
    measure = "limited_state_local_taxes_amount"
    kept = _hawaii_district_file_rows(measure, 100, 200, source_column_id="A18460")
    excluded = _hawaii_district_file_rows(measure, 20, 40, source_column_id="A18425")
    for fact in excluded:
        fact["layout"]["record_set_id"] += ".excluded"
        fact["lineage"]["source_record_id"] += ".excluded"
    rows = excluded + kept if reverse else kept + excluded
    feed = [*packaged_reference_facts(), *rows]
    registry = compile_us_fiscal_target_registry(
        feed,
        congressional_district_vintage_crosswalk=_HI_MERGE_CROSSWALK,
        allow_unaged_dollar_targets=True,
    )
    (merged,) = [
        s
        for s in registry.specs
        if s.metadata.get("source_measure_id") == measure
        and s.metadata["ledger_geography_level"] == "congressional_district"
    ]
    assert float(merged.metadata["cross_grain_value_before"]) == 300
    assert merged.value == 300
    receipt = us_fiscal_target_exclusion_receipt(
        feed, congressional_district_vintage_crosswalk=_HI_MERGE_CROSSWALK
    )
    rule = receipt["rules"]["source_column_concept_exclusion"]
    assert rule["source_record_ids"] == sorted(
        f["lineage"]["source_record_id"] for f in excluded
    )


def test_latest_selection_refuses_mixed_period_types():
    older = _soi_income_tax_fact(2023, value=100)
    newer = _soi_income_tax_fact(2024, value=120)
    newer["period"]["type"] = "calendar_year"
    for run in (compile_us_fiscal_target_registry, us_fiscal_target_exclusion_receipt):
        with pytest.raises(
            ValueError, match="Mixed period types.*tax_year.*calendar_year"
        ):
            run([*packaged_reference_facts(), older, newer])


def test_jct_references_require_fiscal_year_even_by_direct_id():
    facts = packaged_reference_facts()
    assert len(facts) == 11
    assert all(f["period"]["type"] == "fiscal_year" for f in facts)
    facts[0]["period"]["type"] = "tax_year"
    with pytest.raises(ValueError, match="requires fiscal_year"):
        compile_us_fiscal_target_registry(facts, allow_unaged_dollar_targets=True)


@pytest.mark.parametrize("source", [2022, 2023])
def test_aging_identifies_both_sides_of_every_link(source):
    from microcosm.build.us_runtime.target_aging import (
        TargetProjectionFactors,
        age_us_dollar_targets,
    )
    from microcosm.calibrate import TargetRegistry, TargetSpec

    spec = TargetSpec(
        name="income",
        entity="household",
        measure="income",
        value=100,
        period=2024,
        source="irs_soi",
        metadata={"measure_mode": "sum", "source_period": str(source)},
    )
    series = "adjusted_gross_income"
    facts = [
        _cbo_income_source_projection_fact(2023, series, value=100),
        _cbo_income_source_projection_fact(2024, series, value=110),
        _soi_national_actual_fact(2022, value=80),
        _soi_national_actual_fact(2023, value=100),
    ]
    denominator, numerator, start, pivot = [
        f["lineage"]["source_record_id"] for f in facts
    ]
    if source == 2022:
        numerator = f"chained:{pivot}+{numerator}"
        denominator = f"chained:{start}+{denominator}"
    aged = age_us_dollar_targets(
        TargetRegistry([spec], country="us"), facts, target_period=2024
    )
    (row,) = aged.specs
    assert row.value == pytest.approx(137.5 if source == 2022 else 110)
    assert row.metadata["aging_factor_source"] == numerator
    assert row.metadata["aging_factor_denominator_source"] == denominator
    factor = TargetProjectionFactors(facts).for_soi_measure(
        series, source_period=source, build_period=2024
    )
    assert factor.denominator_source == denominator
    facts[0]["lineage"]["source_record_id"] = ""
    with pytest.raises(ValueError, match=series):
        TargetProjectionFactors(facts).for_soi_measure(
            series, source_period=source, build_period=2024
        )


@pytest.mark.parametrize(
    "role",
    [
        "social_security_total",
        "snap_total",
        "tanf_total",
        "ssi_total",
        "medicare_part_b_premium_total",
    ],
)
def test_benefit_totals_cannot_use_agi_growth(role):
    from microcosm.build.us_runtime.target_aging import (
        PeriodContractError,
        age_us_dollar_targets,
        enforce_period_contract,
    )
    from microcosm.calibrate import TargetRegistry, TargetSpec

    spec = TargetSpec(
        name=role,
        entity="household",
        measure=role,
        value=100,
        period=2024,
        source="fixture",
        metadata={"measure_mode": "sum", "source_period": "2024", "target_role": role},
    )
    registry = TargetRegistry([spec], country="us")
    facts = [
        _cbo_income_source_projection_fact(year, "adjusted_gross_income", value=value)
        for year, value in ((2024, 100), (2025, 110))
    ]
    current = age_us_dollar_targets(registry, facts, target_period=2024)
    assert current.specs[0].value == 100
    aged = age_us_dollar_targets(registry, facts, target_period=2025)
    with pytest.raises(PeriodContractError, match=f"{role}.*program-specific index"):
        enforce_period_contract(aged, target_period=2025)


def _partial_cms_premium_facts():
    return [
        *packaged_reference_facts(),
        _dynamic_ledger_fact(
            source_record_id=(
                "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount"
            ),
            source_name="irs_soi",
            measure_id="premium_tax_credit_amount",
            value=1000,
            period_value=2022,
            dimensions={"income_range": "all", "filing_status": "all"},
        ),
        _cms_aptc_recipients_fact(st="ca", fips="06", value=2),
        _cms_avg_monthly_fact(st="ca", fips="06", value=10),
        _cbo_income_source_projection_fact(2022, "adjusted_gross_income", value=100),
        _cbo_income_source_projection_fact(2024, "adjusted_gross_income", value=110),
    ]


def test_partial_cms_cannot_age_national_premium_credit_by_income():
    with pytest.raises(ValueError, match="premium_tax_credit_amount.*aca_spending"):
        compile_us_fiscal_target_registry(
            _partial_cms_premium_facts(), target_period=2024, age_targets=True
        )


def test_partial_cms_waiver_keeps_national_premium_credit():
    registry = compile_us_fiscal_target_registry(
        _partial_cms_premium_facts(),
        target_period=2024,
        age_targets=True,
        allow_unaged_dollar_targets=True,
    )
    (national,) = [
        s for s in registry.specs if s.name.endswith(".premium_tax_credit_amount")
    ]
    assert national.value == 1000.0000
    assert national.metadata["aging_factor_source"] == "unavailable"
    assert national.metadata["period_contract_waiver"] == "allow_unaged_dollar_targets"


@pytest.mark.parametrize("role", ["aca_spending", "medicare_part_b_premium_total"])
def test_program_index_waiver(role):
    from microcosm.build.us_runtime.target_aging import (
        PeriodContractError,
        age_us_dollar_targets,
        enforce_period_contract,
    )
    from microcosm.calibrate import TargetRegistry, TargetSpec

    spec = TargetSpec(
        name="published_total",
        entity="household",
        measure=role,
        value=100,
        period=2024,
        source="fixture",
        metadata={"measure_mode": "sum", "source_period": "2022", "target_role": role},
    )
    aged = age_us_dollar_targets(
        TargetRegistry([spec], country="us"),
        _partial_cms_premium_facts(),
        target_period=2024,
    )
    message = f"published_total.*2022.*2024.*{role}.*missing a program-specific index"
    with pytest.raises(PeriodContractError, match=message):
        enforce_period_contract(aged, target_period=2024)
    waived = enforce_period_contract(
        aged, target_period=2024, allow_unaged_dollar_targets=True
    )
    (row,) = waived.specs
    assert row.value == 100.0000
    assert row.metadata["aging_factor_source"] == "unavailable"
    assert row.metadata["period_contract_waiver"] == "allow_unaged_dollar_targets"


@pytest.mark.parametrize("future_first", [True, False])
def test_future_period_type_does_not_conflict(future_first):
    current = _soi_income_tax_fact(2024, value=120)
    current["period"]["type"] = "fiscal_year"
    future = _soi_income_tax_fact(2025, value=150)
    future["period"]["type"] = "calendar_year"
    rows = [future, current] if future_first else [current, future]
    facts = [*packaged_reference_facts(), *rows]
    registry = compile_us_fiscal_target_registry(
        facts, target_period=2024, allow_unaged_dollar_targets=True
    )
    selected = {s.name: s.value for s in registry.specs}
    assert selected[current["lineage"]["source_record_id"]] == 120.0000
    assert future["lineage"]["source_record_id"] not in selected
    us_fiscal_target_exclusion_receipt(facts, target_period=2024)
