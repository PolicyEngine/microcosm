from __future__ import annotations

import json
from pathlib import Path

import pytest

from microcosm.build.country_spec import country_stage_plan, load_country_spec
from microcosm.build.source_manifest import (
    FORBIDDEN_SOURCE_DEPENDENCIES,
    SourceManifest,
)
from microcosm.build.uk_runtime.graph import uk_spine_graph
from microcosm.frame import Frame
from microcosm.graph import compile_graph
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")

ROOT = _TEST_PATHS.repository
UK_PACKAGE = ROOT / "packages/microcosm-build/src/microcosm/build/uk"
CANONICAL_SOURCE_STAGES = UK_PACKAGE / "source_stages.json"
E3_STAGE_NAMES = [
    "frs_employment",
    "frs_council_tax",
    "frs_disability",
    "frs_education",
    "frs_legacy_proxies",
    "frs_education_grant_split",
]
POST_FRS_SPINE_STAGE_NAMES = [
    "age_tail",
    # #791: the relationship grid runs right after the final age is fixed.
    "frs_relationships",
]
E4_STAGE_NAMES = [
    "frs_take_up",
    "frs_person_draws",
    "frs_household_draws",
    # microcosm#931: the BRMA, in frs_brma's place, reads frs_take_up's
    # would_claim_uc through the engine's LHA_category.
    "area_brma",
]
E5_STAGE_NAMES = [
    "was_wealth",
    # #1003: the Lifetime ISA holdings read the was_wealth household draws.
    "was_lisa",
    "regional_property_uprating",
    "high_value_home_support",
    # microcosm#931: regional_home_values (microcosm#1112) retired; was_wealth
    # reads England and Wales main residences off each owner's constituency.
    # #1106: landlords' receipts and finance costs follow the uprated rental
    # property values their coherence receipt reads.
    "property_components",
    # microcosm#1095: annual purchases from the uprated stocks, after the
    # support copies (uk-data#573).
    "property_purchases",
]
E6_STAGE_NAMES = [
    "nts_bus_travel",
    "lcfs_consumption",
    "etb_vat",
    "etb_services",
]
#: E7's two stages that read the raw FRS tabs: the HMRC leaves and the annual
#: income spells join them on raw person ids and fill the misses, so they run
#: on the survey's own rows, before the geographic clones (microcosm#931).
E7_SOURCE_ROW_STAGE_NAMES = [
    "frs_hmrc_spine_leaves",
    "frs_annual_income_spells",
]
#: microcosm#1765: the FRS year ager, after the last stage that reads a year's
#: own rules and before the clones, moves a pooled frame's older years to the
#: anchor year's money, and Scotland's bills are then levelled once.
FRS_YEAR_AGING_STAGE_NAMES = ["frs_year_aging", "scottish_council_tax_level"]
#: microcosm#931: the geographic clones and their keys, after every stage that
#: reads the raw tabs and before the E4 draws, which run on every clone.
GEOGRAPHIC_CLONE_STAGE_NAMES = [
    "geographic_expand",
    "geographic_identity",
]
#: microcosm#931: each clone's area, local authority and fuel-relief flag,
#: after its key and before the E4 draws.
AREA_STAGE_NAMES = [
    "atomic_area_assign",
    "local_authority",
    "rfdr",
]
#: E7's SPI block, which copies the clones' households.
E7_STAGE_NAMES = [
    "spi_support_channel",
    "spi_income_band_donors",
    "hmrc_spi_income_spine",
    # The company cars carve their benefits out of SPI-channel pay right after
    # the income stage writes it, so every later stage reads pay without them
    # (PolicyEngine/uk-autumn-budget-dashboard-2026#316).
    "company_cars",
    # The employment shell redraws the drawn rows' occupation from that carved
    # pay, before the housing shell, and the sub-major group is drawn within
    # the major group it settles (microcosm#1490).
    "spi_employment_shell",
    "aps_occupation",
]
HOUSING_SHELL_STAGE_NAMES = [
    "spi_housing_shell",
]
#: microcosm#931: the support channel's copies take keys and areas of their
#: own right after the housing shell draws their band, by which they are
#: drawn, as FRS rows are by theirs (María's ruling of 2026-11-25).
SPI_COPY_AREAS_STAGE_NAMES = [
    "spi_copy_areas",
]
#: microcosm#931: Great Britain private renters' rents off their BRMA's list,
#: after the housing shell draws the SPI copies' tenure, bedrooms and rents.
PRIVATE_RENT_STAGE_NAMES = [
    "private_rent",
]
#: microcosm#931: Great Britain council tax at each household's drawn local
#: authority, after the private rents and just before the WAS chain.
COUNCIL_TAX_LOCALISE_STAGE_NAMES = [
    "council_tax_localise",
]
UC_REPORTER_REDRAW_STAGE_NAMES = [
    "uc_reporter_redraw",
]
SPI_BENEFIT_COHERENCE_STAGE_NAMES = [
    "spi_benefit_coherence",
]
UC_COHERENCE_STAGE_NAMES = [
    "uc_capital_coherence",
]
# microcosm#1334: the Universal Credit redraw reads the post-SPI awards and the
# capital UC capital coherence sets, and writes would_claim_uc before the Move
# to UC claim draw reads it.
# microcosm#1095 (Y1): the UC limited capability flags, from DWP's admin-linked
# status on linked FRS claims and the engine's proxy elsewhere, before the
# redraw reads entitlement.
UC_LIMITED_CAPABILITY_STAGE_NAMES = [
    "uc_limited_capability",
]
# B1 of microcosm#1710: the UC housing costs element claim flag, from DWP's
# award statement on linked FRS claims and a draw elsewhere, before the
# redraw reads entitlement.
UC_HOUSING_COSTS_CLAIM_STAGE_NAMES = [
    "uc_housing_costs_claim",
]
UC_TAKE_UP_STAGE_NAMES = [
    "uc_take_up",
]
# microcosm#1095: the Move to UC claim draw reads the final legacy and UC
# receipts and would_claim_uc (uk-data#534).
UC_LEGACY_CLOSURE_TAKE_UP_STAGE_NAMES = [
    "uc_legacy_closure_take_up",
]
PENSION_CREDIT_TAKE_UP_STAGE_NAMES = [
    "pension_credit_take_up",
]
# microcosm#2040: the TV licence draw reads the redrawn Pension Credit claims.
TV_LICENCE_HOLDING_STAGE_NAMES = [
    "tv_licence_holding",
]
CHILD_BENEFIT_TAKE_UP_STAGE_NAMES = [
    "child_benefit_take_up",
]
E9_STAGE_NAMES = [
    "uc_deduction_attributes",
]
E8_STAGE_NAMES = [
    "cgt_support_split",
    "cgt_incidence_clone",
    "hmrc_cgt_gains_spine",
    "cgt_incidence_anchor",
    # microcosm#1063: the residential split carries the flag as weight and
    # the asset-type stage types its arms, so both run after the anchor.
    "cgt_residential_split",
    "hmrc_cgt_asset_type_spine",
    "salary_sacrifice",
    # microcosm#1095 B5: the Carer's Allowance draw reads the earnings test on
    # the pay salary sacrifice converts, each draw keyed on lineage so that a
    # CGT copy claims with the member it copies (microcosm#1319).
    "carers_allowance_take_up",
    "student_loans",
    # The copies' childcare re-draw runs after every copy stage, before the
    # private-school attendance ranks households on net income (which counts
    # the childcare entitlements).
    "childcare_copy_take_up",
    # microcosm#1095: the stored private-school attendance runs after them.
    "private_school_attendance",
    # microcosm#1415: the ISA subscriptions run on final incomes; nothing
    # reads their outputs.
    "isa_subscriptions",
    # microcosm#1095 (P1): every PIP recipient's points, drawn within the
    # stored awards, which the release then drops for the engine to derive.
    "pip_points",
    # microcosm#1428: the self-employed's gross receipts run on final
    # profits; only the engine's trading allowance reads them.
    "trading_allowance_receipts",
    # microcosm#1095: the UC new-claimant draw runs last, once every writer of
    # an input the award reads has run.
    "uc_new_claimant_draw",
]
UK_SOURCE_STAGE_NAMES = [
    "frs_spine",
    *POST_FRS_SPINE_STAGE_NAMES,
    *E3_STAGE_NAMES,
    *E7_SOURCE_ROW_STAGE_NAMES,
    *FRS_YEAR_AGING_STAGE_NAMES,
    *GEOGRAPHIC_CLONE_STAGE_NAMES,
    *AREA_STAGE_NAMES,
    *E4_STAGE_NAMES,
    # The SPI block runs before the income-conditioned donor imputations, so
    # E5 and E6 impute onto the SPI rows from their SPI incomes.
    *E7_STAGE_NAMES,
    *HOUSING_SHELL_STAGE_NAMES,
    *SPI_COPY_AREAS_STAGE_NAMES,
    *PRIVATE_RENT_STAGE_NAMES,
    *COUNCIL_TAX_LOCALISE_STAGE_NAMES,
    *E5_STAGE_NAMES,
    *E6_STAGE_NAMES,
    *UC_REPORTER_REDRAW_STAGE_NAMES,
    *SPI_BENEFIT_COHERENCE_STAGE_NAMES,
    *UC_COHERENCE_STAGE_NAMES,
    *UC_LIMITED_CAPABILITY_STAGE_NAMES,
    *UC_HOUSING_COSTS_CLAIM_STAGE_NAMES,
    *UC_TAKE_UP_STAGE_NAMES,
    *UC_LEGACY_CLOSURE_TAKE_UP_STAGE_NAMES,
    *PENSION_CREDIT_TAKE_UP_STAGE_NAMES,
    *TV_LICENCE_HOLDING_STAGE_NAMES,
    *CHILD_BENEFIT_TAKE_UP_STAGE_NAMES,
    *E9_STAGE_NAMES,
    *E8_STAGE_NAMES,
]


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _identity(frame: Frame) -> Frame:
    return frame


def _uk_graph_stage_names(spec) -> list[str]:
    manifest_stages = {stage.stage for stage in spec.sources.stages}
    return [
        node_id
        for node_id in compile_graph(uk_spine_graph(spec)).order
        if node_id in manifest_stages
    ]


def _assert_no_forbidden_dependency(value: object) -> None:
    text = json.dumps(value, sort_keys=True).lower()
    for dependency in FORBIDDEN_SOURCE_DEPENDENCIES:
        assert dependency not in text


class TestUKSourceStagesManifest:
    def test_source_stages_json_loads_as_shared_manifest(self) -> None:
        manifest = SourceManifest.from_mapping(_load_json(CANONICAL_SOURCE_STAGES))

        assert manifest.country == "uk"
        assert manifest.version == 1
        assert [stage.stage for stage in manifest.stages] == UK_SOURCE_STAGE_NAMES

    def test_country_spec_declares_uk_source_stages(self) -> None:
        spec = load_country_spec("uk")

        assert spec.sources is not None
        assert [stage.stage for stage in spec.sources.stages] == UK_SOURCE_STAGE_NAMES

    def test_e7_block_sits_between_e4_and_e5(self) -> None:
        # The SPI support rows must exist before the income-conditioned donor
        # imputations run, or they inherit their FRS parent's draws.
        canonical = _load_json(CANONICAL_SOURCE_STAGES)
        names = [stage["stage"] for stage in canonical["stages"]]

        assert names[names.index("area_brma") + 1 : names.index("was_wealth")] == [
            *E7_STAGE_NAMES,
            *HOUSING_SHELL_STAGE_NAMES,
            *SPI_COPY_AREAS_STAGE_NAMES,
            *PRIVATE_RENT_STAGE_NAMES,
            *COUNCIL_TAX_LOCALISE_STAGE_NAMES,
        ]
        assert "frs_brma" not in names

    def test_the_geographic_clones_follow_the_raw_tab_readers_and_precede_e4(
        self,
    ) -> None:
        # The HMRC leaves and the annual income spells join the raw FRS tabs on
        # raw person ids, so they run on the survey's own rows, and the E4
        # draws then run on every geographic clone, each clone with its area
        # (microcosm#931). The year ager runs between them, on the survey's
        # rows (microcosm#1765).
        canonical = _load_json(CANONICAL_SOURCE_STAGES)
        names = [stage["stage"] for stage in canonical["stages"]]

        assert names[
            names.index(E3_STAGE_NAMES[-1]) + 1 : names.index(E4_STAGE_NAMES[0])
        ] == [
            *E7_SOURCE_ROW_STAGE_NAMES,
            *FRS_YEAR_AGING_STAGE_NAMES,
            *GEOGRAPHIC_CLONE_STAGE_NAMES,
            *AREA_STAGE_NAMES,
        ]

    def test_e5_and_e6_follow_e7_and_precede_the_uc_rewrites(self) -> None:
        # uc_reporter_redraw stays after the donor stages: its engine screen
        # reads the WAS capital proxy where the FRS capital answer is missing.
        # The CGT block opens with the support split (microcosm#1045).
        canonical = _load_json(CANONICAL_SOURCE_STAGES)
        names = [stage["stage"] for stage in canonical["stages"]]

        assert names[
            names.index(E7_STAGE_NAMES[-1]) + 1 : names.index("cgt_support_split")
        ] == [
            *HOUSING_SHELL_STAGE_NAMES,
            *SPI_COPY_AREAS_STAGE_NAMES,
            *PRIVATE_RENT_STAGE_NAMES,
            *COUNCIL_TAX_LOCALISE_STAGE_NAMES,
            *E5_STAGE_NAMES,
            *E6_STAGE_NAMES,
            *UC_REPORTER_REDRAW_STAGE_NAMES,
            *SPI_BENEFIT_COHERENCE_STAGE_NAMES,
            *UC_COHERENCE_STAGE_NAMES,
            *UC_LIMITED_CAPABILITY_STAGE_NAMES,
            *UC_HOUSING_COSTS_CLAIM_STAGE_NAMES,
            *UC_TAKE_UP_STAGE_NAMES,
            *UC_LEGACY_CLOSURE_TAKE_UP_STAGE_NAMES,
            *PENSION_CREDIT_TAKE_UP_STAGE_NAMES,
            *TV_LICENCE_HOLDING_STAGE_NAMES,
            *CHILD_BENEFIT_TAKE_UP_STAGE_NAMES,
            *E9_STAGE_NAMES,
        ]

    def test_council_tax_localise_runs_after_private_rent_and_before_the_was_chain(
        self,
    ) -> None:
        # microcosm#931 (María, 13 Nov): the council-tax localisation runs
        # right after private_rent and just before was_wealth: after the SPI
        # income fill and the housing shell, which keep reading the FRS bill,
        # and before every stage that reads the localised bill.
        canonical = _load_json(CANONICAL_SOURCE_STAGES)
        names = [stage["stage"] for stage in canonical["stages"]]
        position = names.index("council_tax_localise")

        assert names[position - 1] == "private_rent"
        assert names[position + 1] == "was_wealth"
        for earlier in ("hmrc_spi_income_spine", "spi_housing_shell"):
            assert names.index(earlier) < position, earlier
        for later in (
            "was_lisa",
            "regional_property_uprating",
            "high_value_home_support",
            "nts_bus_travel",
            "lcfs_consumption",
            "etb_vat",
            "etb_services",
            "private_school_attendance",
        ):
            assert names.index(later) > position, later

    def test_no_stage_from_the_area_draw_to_council_tax_localise_moves_a_draw_input(
        self,
    ) -> None:
        # The localisation recomputes each household's draw cell from the
        # inputs atomic_area_assign drew its area on, so no stage from the
        # draw to the localisation writes them. The one exception is the
        # housing shell's band, drawn for the rows the SPI support channel
        # copied, whose cell is their region by households either way
        # (microcosm#931).
        manifest = SourceManifest.from_mapping(_load_json(CANONICAL_SOURCE_STAGES))
        stages = list(manifest.stages)
        names = [stage.stage for stage in stages]
        between = stages[
            names.index("atomic_area_assign") : names.index("council_tax_localise") + 1
        ]

        def writers(column: str) -> list[str]:
            return [
                stage.stage
                for stage in between
                if column in stage.outputs or column in stage.rewrites
            ]

        for column in ("region", "imd_decile", "council_tax_band_observed"):
            assert writers(column) == [], column
        assert writers("council_tax_band") == ["spi_housing_shell"]

    def test_after_council_tax_localise_only_high_value_copies_council_tax_moves(
        self,
    ) -> None:
        # The localisation is the only writer of the paid bill it keeps for
        # the WAS chain's predictor. After it, only the high-value home
        # support rewrites the bill, the rebate and the reported reduction,
        # rescaling its copies' to the authority each copy draws (María's
        # ruling of 2026-11-25), and no stage writes them as outputs
        # (microcosm#931).
        manifest = SourceManifest.from_mapping(_load_json(CANONICAL_SOURCE_STAGES))
        stages = list(manifest.stages)
        names = [stage.stage for stage in stages]
        for stage in stages[names.index("council_tax_localise") + 1 :]:
            for column in (
                "council_tax",
                "council_tax_rebate",
                "council_tax_benefit_reported",
                "council_tax_frs_bill",
            ):
                assert column not in stage.outputs, (stage.stage, column)
                if (
                    stage.stage == "high_value_home_support"
                    and column != "council_tax_frs_bill"
                ):
                    assert column in stage.rewrites, (stage.stage, column)
                else:
                    assert column not in stage.rewrites, (stage.stage, column)

    def test_age_tail_runs_immediately_after_frs_spine(self) -> None:
        canonical = _load_json(CANONICAL_SOURCE_STAGES)
        spine = [stage["stage"] for stage in canonical["stages"]]

        assert spine[1] == "age_tail"

    def test_age_tail_position_owns_the_only_later_age_rewrite_guard(self) -> None:
        manifest = SourceManifest.from_mapping(_load_json(CANONICAL_SOURCE_STAGES))
        stages = list(manifest.stages)
        names = [stage.stage for stage in stages]
        age_tail_index = names.index("age_tail")

        assert age_tail_index == names.index("frs_spine") + 1
        for stage in stages[age_tail_index + 1 :]:
            assert "age" not in stage.outputs, stage.stage
            assert "age" not in stage.rewrites, stage.stage

    def test_no_stage_after_aps_occupation_writes_an_occupation_group(self) -> None:
        # aps_occupation checks that the sub-major group nests in the major
        # group; that holds on the shipped frame only while no later stage
        # writes either (microcosm#1490). The clones copy whole rows.
        manifest = SourceManifest.from_mapping(_load_json(CANONICAL_SOURCE_STAGES))
        stages = list(manifest.stages)
        names = [stage.stage for stage in stages]
        for stage in stages[names.index("aps_occupation") + 1 :]:
            for column in ("soc2020_major_group", "soc2020_sub_major_group"):
                assert column not in stage.outputs, stage.stage
                assert column not in stage.rewrites, stage.stage

    def test_e8_block_is_final_and_all_stages_are_canonical(self) -> None:
        canonical = _load_json(CANONICAL_SOURCE_STAGES)
        names = [stage["stage"] for stage in canonical["stages"]]
        start = names.index(E8_STAGE_NAMES[0])
        assert names[start:] == E8_STAGE_NAMES
        assert "frs_hmrc_retained_leaves" not in names
        assert "hmrc_spi_income" not in names

    def test_country_stage_plan_assembles_spine_plan(self) -> None:
        spec = load_country_spec("uk")
        implementations = {name: _identity for name in UK_SOURCE_STAGE_NAMES}
        graph_stage_names = _uk_graph_stage_names(spec)
        plan = country_stage_plan(
            spec,
            implementations,
            stage_names=tuple(graph_stage_names),
        )

        assert [stage.name for stage in plan.stages] == graph_stage_names

    @pytest.mark.parametrize(
        "implementations, match",
        [
            ({"frs_spine": _identity}, "missing"),
            (
                {
                    "frs_spine": _identity,
                    "frs_employment": _identity,
                    "frs_council_tax": _identity,
                    "frs_disability": _identity,
                    "frs_education": _identity,
                    "frs_legacy_proxies": _identity,
                    "frs_education_grant_split": _identity,
                    "frs_take_up": _identity,
                    "frs_person_draws": _identity,
                    "frs_household_draws": _identity,
                    "atomic_area_assign": _identity,
                    "local_authority": _identity,
                    "rfdr": _identity,
                    "area_brma": _identity,
                    "spi_copy_areas": _identity,
                    "private_rent": _identity,
                    "council_tax_localise": _identity,
                    "was_wealth": _identity,
                    "was_lisa": _identity,
                    "nts_bus_travel": _identity,
                    "regional_property_uprating": _identity,
                    "high_value_home_support": _identity,
                    "property_components": _identity,
                    "property_purchases": _identity,
                    "lcfs_consumption": _identity,
                    "etb_vat": _identity,
                    "etb_services": _identity,
                    "frs_hmrc_spine_leaves": _identity,
                    "frs_annual_income_spells": _identity,
                    "frs_year_aging": _identity,
                    "scottish_council_tax_level": _identity,
                    "geographic_expand": _identity,
                    "geographic_identity": _identity,
                    "spi_support_channel": _identity,
                    "spi_income_band_donors": _identity,
                    "hmrc_spi_income_spine": _identity,
                    "spi_housing_shell": _identity,
                    "uc_reporter_redraw": _identity,
                    "spi_benefit_coherence": _identity,
                    "uc_capital_coherence": _identity,
                    "uc_limited_capability": _identity,
                    "uc_housing_costs_claim": _identity,
                    "uc_take_up": _identity,
                    "uc_legacy_closure_take_up": _identity,
                    "pension_credit_take_up": _identity,
                    "tv_licence_holding": _identity,
                    "child_benefit_take_up": _identity,
                    "carers_allowance_take_up": _identity,
                    "uc_deduction_attributes": _identity,
                    "cgt_support_split": _identity,
                    "cgt_incidence_clone": _identity,
                    "hmrc_cgt_gains_spine": _identity,
                    "cgt_incidence_anchor": _identity,
                    "cgt_residential_split": _identity,
                    "hmrc_cgt_asset_type_spine": _identity,
                    "salary_sacrifice": _identity,
                    "student_loans": _identity,
                    "private_school_attendance": _identity,
                    "isa_subscriptions": _identity,
                    "pip_points": _identity,
                    "trading_allowance_receipts": _identity,
                    "uc_new_claimant_draw": _identity,
                    "company_cars": _identity,
                    "spi_employment_shell": _identity,
                    "aps_occupation": _identity,
                    "childcare_copy_take_up": _identity,
                    "age_tail": _identity,
                    "frs_relationships": _identity,
                    "hmrc_spi_income_fallback": _identity,
                },
                "Unknown stage implementation",
            ),
        ],
    )
    def test_country_stage_plan_refuses_missing_or_unknown_uk_stage(
        self,
        implementations,
        match: str,
    ) -> None:
        spec = load_country_spec("uk")

        with pytest.raises(ValueError, match=match):
            country_stage_plan(spec, implementations)


class TestDeclaredOutputsAreWrittenColumns:
    """Declared outputs must name columns the stages actually write.

    Outputs are load-bearing (``country_stage_plan`` compiles them into
    ``StagePlan.produces``), and the licensed-data acceptance for this
    migration caught a declared output that was an SPI *concept* rather
    than a persisted column — harmless while nothing read the field,
    refused at full rung once it did. This pins every declared output to
    a named runtime written-column constant so the class cannot recur
    without a licensed build to find it (microcosm#690 review).
    """

    def test_stage1_outputs_are_exactly_the_retained_leaf_columns(self) -> None:
        from microcosm.build.uk_runtime.frs_hmrc_source import (
            FRS_HMRC_RETAINED_LEAF_COLUMNS,
        )

        spec = load_country_spec("uk")
        stages = {stage.stage: stage for stage in spec.sources.stages}
        stage1 = stages["frs_hmrc_spine_leaves"]
        assert stage1.outputs == (
            *FRS_HMRC_RETAINED_LEAF_COLUMNS,
            "employer_pension_contributions",
        )

    def test_e3_outputs_are_backed_by_runtime_written_columns(self) -> None:
        from microcosm.build.uk_runtime.etb_services import (
            UK_ETB_SERVICES_NONNEGATIVE_OUTPUT_COLUMNS,
            UK_ETB_SERVICES_OUTPUT_COLUMNS,
        )
        from microcosm.build.uk_runtime.etb_vat import (
            UK_ETB_VAT_NONNEGATIVE_OUTPUT_COLUMNS,
            UK_ETB_VAT_OUTPUT_COLUMNS,
        )
        from microcosm.build.uk_runtime.frs_brma import FRS_BRMA_OUTPUT_COLUMNS
        from microcosm.build.uk_runtime.frs_council_tax import (
            FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN,
            FRS_COUNCIL_TAX_OUTPUT_COLUMNS,
        )
        from microcosm.build.uk_runtime.frs_disability import (
            CARER_LINK_COLUMN,
            FRS_DISABILITY_OUTPUT_COLUMNS,
        )
        from microcosm.build.uk_runtime.frs_education import (
            FRS_EDUCATION_OUTPUT_COLUMNS,
        )
        from microcosm.build.uk_runtime.frs_education_grants import (
            FRS_EDUCATION_GRANT_OUTPUT_COLUMNS,
            FRS_EDUCATION_GRANT_REWRITES,
        )
        from microcosm.build.uk_runtime.frs_employment import (
            FRS_EMPLOYMENT_OUTPUT_COLUMNS,
        )
        from microcosm.build.uk_runtime.frs_household_draws import (
            FRS_HOUSEHOLD_DRAW_OUTPUT_COLUMNS,
        )
        from microcosm.build.uk_runtime.frs_legacy_proxies import (
            FRS_LEGACY_PROXY_OUTPUT_COLUMNS,
        )
        from microcosm.build.uk_runtime.frs_person_draws import (
            FRS_PERSON_DRAW_NONNEGATIVE_OUTPUT_COLUMNS,
            FRS_PERSON_DRAW_OUTPUT_COLUMNS,
        )
        from microcosm.build.uk_runtime.frs_take_up import (
            FRS_TAKE_UP_NONNEGATIVE_OUTPUT_COLUMNS,
            FRS_TAKE_UP_OUTPUT_COLUMNS,
            FRS_TAKE_UP_PERSON_OUTPUT_COLUMNS,
        )
        from microcosm.build.uk_runtime.lcfs_consumption import (
            UK_LCFS_CONSUMPTION_NONNEGATIVE_OUTPUT_COLUMNS,
            UK_LCFS_CONSUMPTION_OUTPUT_COLUMNS,
            UK_LCFS_CONSUMPTION_PERSON_OUTPUT_COLUMNS,
        )
        from microcosm.build.uk_runtime.regional_uprating import (
            UK_REGIONAL_PROPERTY_REWRITES,
        )
        from microcosm.build.uk_runtime.uc_deduction_attributes import (
            UC_DEDUCTION_NONNEGATIVE_OUTPUT_COLUMNS,
            UC_DEDUCTION_OUTPUT_COLUMNS,
        )
        from microcosm.build.uk_runtime.was_lisa import (
            UK_WAS_LISA_NONNEGATIVE_OUTPUT_COLUMNS,
            UK_WAS_LISA_OUTPUT_COLUMNS,
        )
        from microcosm.build.uk_runtime.was_wealth import (
            UK_WAS_WEALTH_LOCALISED_NONNEGATIVE_OUTPUT_COLUMNS,
            UK_WAS_WEALTH_LOCALISED_OUTPUT_COLUMNS,
            UK_WAS_WEALTH_STAGE_OUTPUT_COLUMNS,
        )

        spec = load_country_spec("uk")
        stages = {stage.stage: stage for stage in spec.sources.stages}

        assert stages["frs_employment"].outputs == FRS_EMPLOYMENT_OUTPUT_COLUMNS
        assert stages["frs_council_tax"].outputs == FRS_COUNCIL_TAX_OUTPUT_COLUMNS
        # The bill and its provenance, which council_tax_localise reads
        # (microcosm#931).
        assert FRS_COUNCIL_TAX_OUTPUT_COLUMNS == (
            "council_tax",
            FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN,
        )
        # The carer link (A3) writes after the categories and flags, which the
        # SPI refreshes re-derive row by row on their own.
        assert stages["frs_disability"].outputs == (
            *FRS_DISABILITY_OUTPUT_COLUMNS,
            CARER_LINK_COLUMN,
        )
        assert stages["frs_education"].outputs == FRS_EDUCATION_OUTPUT_COLUMNS
        assert stages["frs_legacy_proxies"].outputs == FRS_LEGACY_PROXY_OUTPUT_COLUMNS
        assert (
            stages["frs_education_grant_split"].outputs
            == FRS_EDUCATION_GRANT_OUTPUT_COLUMNS
        )
        assert (
            stages["frs_education_grant_split"].rewrites == FRS_EDUCATION_GRANT_REWRITES
        )
        assert stages["frs_take_up"].outputs == (
            *FRS_TAKE_UP_OUTPUT_COLUMNS,
            *FRS_TAKE_UP_PERSON_OUTPUT_COLUMNS,
        )
        assert (
            stages["frs_take_up"].nonnegative_outputs
            == FRS_TAKE_UP_NONNEGATIVE_OUTPUT_COLUMNS
        )
        assert stages["frs_person_draws"].outputs == FRS_PERSON_DRAW_OUTPUT_COLUMNS
        assert (
            stages["frs_person_draws"].nonnegative_outputs
            == FRS_PERSON_DRAW_NONNEGATIVE_OUTPUT_COLUMNS
        )
        assert (
            stages["frs_household_draws"].outputs == FRS_HOUSEHOLD_DRAW_OUTPUT_COLUMNS
        )
        # microcosm#931: area_brma writes frs_brma's one column.
        assert stages["area_brma"].outputs == FRS_BRMA_OUTPUT_COLUMNS
        # microcosm#931: the chain's outputs and the draw its area home
        # values keep, after the main residence it is the draw of, then the
        # point each owner read its knots at (microcosm#1815).
        assert stages["was_wealth"].outputs == UK_WAS_WEALTH_LOCALISED_OUTPUT_COLUMNS
        assert set(stages["was_wealth"].outputs) - set(
            UK_WAS_WEALTH_STAGE_OUTPUT_COLUMNS
        ) == {"main_residence_value_rank_basis", "main_residence_value_slice_point"}
        assert (
            stages["was_wealth"].nonnegative_outputs
            == UK_WAS_WEALTH_LOCALISED_NONNEGATIVE_OUTPUT_COLUMNS
        )
        assert stages["was_lisa"].outputs == UK_WAS_LISA_OUTPUT_COLUMNS
        assert (
            stages["was_lisa"].nonnegative_outputs
            == UK_WAS_LISA_NONNEGATIVE_OUTPUT_COLUMNS
        )
        assert stages["uc_deduction_attributes"].outputs == UC_DEDUCTION_OUTPUT_COLUMNS
        assert (
            stages["uc_deduction_attributes"].nonnegative_outputs
            == UC_DEDUCTION_NONNEGATIVE_OUTPUT_COLUMNS
        )
        assert stages["regional_property_uprating"].outputs == ()
        assert (
            stages["regional_property_uprating"].rewrites
            == UK_REGIONAL_PROPERTY_REWRITES
        )
        assert stages["lcfs_consumption"].outputs == (
            *UK_LCFS_CONSUMPTION_OUTPUT_COLUMNS,
            *UK_LCFS_CONSUMPTION_PERSON_OUTPUT_COLUMNS,
        )
        assert (
            stages["lcfs_consumption"].nonnegative_outputs
            == UK_LCFS_CONSUMPTION_NONNEGATIVE_OUTPUT_COLUMNS
        )
        assert stages["etb_vat"].outputs == UK_ETB_VAT_OUTPUT_COLUMNS
        assert (
            stages["etb_vat"].nonnegative_outputs
            == UK_ETB_VAT_NONNEGATIVE_OUTPUT_COLUMNS
        )
        assert stages["etb_services"].outputs == UK_ETB_SERVICES_OUTPUT_COLUMNS
        assert (
            stages["etb_services"].nonnegative_outputs
            == UK_ETB_SERVICES_NONNEGATIVE_OUTPUT_COLUMNS
        )

    def test_e7_outputs_and_rewrites_are_backed_by_runtime_constants(self) -> None:
        from microcosm.build.uk_runtime.spi_spine import (
            UK_FRS_HMRC_SPINE_LEAF_OUTPUT_COLUMNS,
            UK_SPI_INCOME_SPINE_NONNEGATIVE_OUTPUT_COLUMNS,
            UK_SPI_INCOME_SPINE_OUTPUT_COLUMNS,
            UK_SPI_INCOME_SPINE_REWRITE_COLUMNS,
            UK_SPI_SUPPORT_CHANNEL_OUTPUT_COLUMNS,
        )

        spec = load_country_spec("uk")
        stages = {stage.stage: stage for stage in spec.sources.stages}

        assert (
            stages["frs_hmrc_spine_leaves"].outputs
            == UK_FRS_HMRC_SPINE_LEAF_OUTPUT_COLUMNS
        )
        assert (
            stages["spi_support_channel"].outputs
            == UK_SPI_SUPPORT_CHANNEL_OUTPUT_COLUMNS
        )
        income = stages["hmrc_spi_income_spine"]
        assert income.outputs == UK_SPI_INCOME_SPINE_OUTPUT_COLUMNS
        assert income.nonnegative_outputs == (
            UK_SPI_INCOME_SPINE_NONNEGATIVE_OUTPUT_COLUMNS
        )
        assert income.rewrites == UK_SPI_INCOME_SPINE_REWRITE_COLUMNS
        assert not (set(income.outputs) & set(income.rewrites))

    def test_council_tax_localise_outputs_and_rewrites_are_runtime_constants(
        self,
    ) -> None:
        # The kept paid bill is the stage's one output; it rewrites the bill,
        # the rebate and the reported reduction (microcosm#931).
        from microcosm.build.uk_runtime.spine_council_tax import (
            COUNCIL_TAX_FRS_BILL_COLUMN,
            UK_COUNCIL_TAX_LOCALISE_OUTPUT_COLUMNS,
            UK_COUNCIL_TAX_LOCALISE_REWRITES,
        )

        stage = load_country_spec("uk").sources.stage_map()["council_tax_localise"]

        assert stage.outputs == UK_COUNCIL_TAX_LOCALISE_OUTPUT_COLUMNS
        assert stage.outputs == (COUNCIL_TAX_FRS_BILL_COLUMN,)
        assert stage.nonnegative_outputs == (COUNCIL_TAX_FRS_BILL_COLUMN,)
        assert stage.rewrites == UK_COUNCIL_TAX_LOCALISE_REWRITES
        assert not (set(stage.outputs) & set(stage.rewrites))

    def test_the_housing_shell_declares_the_band_d_and_its_council_tax_derive(
        self,
    ) -> None:
        # The housing shell declares the Scottish Band D resource's feed
        # check as the council-tax localisation declares it, its imputation,
        # and the derive of the council tax it rewrites on Great Britain's SPI
        # copies, in that order, and the localisation's two Band D artifacts.
        # It writes no new column (microcosm#931).
        from microcosm.build.uk_runtime.spi_housing_council_tax import (
            UK_SPI_HOUSING_COUNCIL_TAX_ARTIFACTS,
            UK_SPI_HOUSING_COUNCIL_TAX_OUTPUT,
        )

        stages = load_country_spec("uk").sources.stage_map()
        shell, localiser = stages["spi_housing_shell"], stages["council_tax_localise"]

        assert [operation.kind for operation in shell.operations] == [
            "verify_vendored_fact_resource",
            "impute_spi_housing_shell",
            "derive",
        ]
        verify, _, derive = shell.operations
        (localiser_verify,) = (
            operation
            for operation in localiser.operations
            if operation.kind == "verify_vendored_fact_resource"
        )
        assert dict(verify.parameters) == dict(localiser_verify.parameters)
        assert derive.parameters["output"] == UK_SPI_HOUSING_COUNCIL_TAX_OUTPUT
        assert derive.parameters["output"] in shell.rewrites
        assert [dict(artifact) for artifact in shell.artifacts] == [
            dict(artifact) for artifact in localiser.artifacts
        ]
        assert (
            tuple(
                (artifact["role"], artifact["resource"]) for artifact in shell.artifacts
            )
            == UK_SPI_HOUSING_COUNCIL_TAX_ARTIFACTS
        )
        assert shell.outputs == ()

    def test_e8_outputs_and_rewrites_are_backed_by_runtime_constants(self) -> None:
        from microcosm.build.uk_runtime.cgt_structure import HOUSEHOLD_IS_CGT_CLONE
        from microcosm.build.uk_runtime.cgt_support import (
            CGT_SUPPORT_COPIES_COLUMN,
            CGT_SUPPORT_COPY_INDEX_COLUMN,
            HOUSEHOLD_IS_CGT_SUPPORT_COPY,
        )
        from microcosm.build.uk_runtime.salary_sacrifice import (
            SALSAC_OUTPUT,
            SALSAC_PRE_CONVERSION_PAY_COLUMN,
        )

        stages = load_country_spec("uk").sources.stage_map()

        assert stages["cgt_incidence_clone"].outputs == (
            HOUSEHOLD_IS_CGT_CLONE,
            "capital_gains",
        )
        assert stages["cgt_incidence_clone"].rewrites == ("capital_gains",)
        assert stages["cgt_support_split"].outputs == (
            HOUSEHOLD_IS_CGT_SUPPORT_COPY,
            CGT_SUPPORT_COPIES_COLUMN,
            CGT_SUPPORT_COPY_INDEX_COLUMN,
        )
        assert stages["cgt_support_split"].rewrites == ()
        assert stages["hmrc_cgt_gains_spine"].outputs == ("capital_gains",)
        assert stages["hmrc_cgt_gains_spine"].rewrites == ("capital_gains",)
        assert stages["salary_sacrifice"].outputs == (
            SALSAC_OUTPUT,
            "pension_contributions_via_bonus_sacrifice",
            "employee_pension_contributions",
            "employment_income",
            SALSAC_PRE_CONVERSION_PAY_COLUMN,
        )
        assert stages["student_loans"].outputs == ("student_loan_plan",)


class TestE3ManifestLockstep:
    def test_e3_raw_tab_pins_match_spine_artifacts(self) -> None:
        spec = load_country_spec("uk")
        stages = {stage.stage: stage for stage in spec.sources.stages}
        spine_pins = {
            (artifact["table"], artifact["vintage"]): (
                artifact["locator"],
                artifact["sha256"],
                artifact["size_bytes"],
            )
            for artifact in stages["frs_spine"].artifacts
        }

        for stage_name in E3_STAGE_NAMES:
            for artifact in stages[stage_name].artifacts:
                # frs_council_tax also reads a vendored public resource (S2(a)),
                # which is no raw tab and carries no tab pin.
                if artifact.get("kind") == "public_aggregate_reference":
                    continue
                assert (
                    artifact["locator"],
                    artifact["sha256"],
                    artifact["size_bytes"],
                ) == spine_pins[artifact["table"], artifact["vintage"]]

    def test_e3_operation_kinds_are_declared_in_order(self) -> None:
        spec = load_country_spec("uk")
        stages = {stage.stage: stage for stage in spec.sources.stages}

        assert [op.kind for op in stages["frs_employment"].operations] == [
            "read_tables",
            "map_coded_amounts",
        ]
        # The bill, then its provenance (microcosm#931); Scotland's level runs
        # in its own stage, after the years are aged (microcosm#1765).
        assert [op.kind for op in stages["frs_council_tax"].operations] == [
            "read_tables",
            "impute_cell_means",
            "derive",
        ]
        assert [op.kind for op in stages["scottish_council_tax_level"].operations] == [
            "verify_vendored_fact_resource",
            "level_scottish_council_tax",
        ]
        assert [op.kind for op in stages["frs_disability"].operations] == [
            "derive",
            "derive",
            "derive",
        ]
        assert [op.kind for op in stages["frs_education"].operations] == [
            "read_tables",
            "derive",
            "impute_cell_means",
        ]
        assert [op.kind for op in stages["frs_legacy_proxies"].operations] == [
            "read_tables",
            "materialize_rules_engine_predictors",
            "derive",
        ]
        assert [op.kind for op in stages["frs_education_grant_split"].operations] == [
            "materialize_rules_engine_predictors",
            "materialize_rules_engine_predictors",
            "derive",
        ]
        assert [op.kind for op in stages["frs_take_up"].operations] == [
            "aggregate_person_to_benunit",
            "aggregate_person_to_benunit",
            "assign_binary_with_anchored_residual",
            "assign_binary_from_rate",
            "assign_binary_with_anchored_residual",
            "assign_binary_with_anchored_residual",
            "assign_binary_from_rate",
            "assign_binary_from_rate",
            "assign_binary_from_rate",
            "assign_binary_from_rate",
            "assign_binary_from_banded_rates",
            "assign_clipped_normal",
            "assign_binary_from_rate",
            "assign_binary_from_rate",
        ]
        assert [op.kind for op in stages["frs_person_draws"].operations] == [
            "assign_binary_from_rate",
            "assign_binary_from_banded_rates",
            "assign_uniform_draw",
            "assign_period_constant",
            "assign_binary_from_rate",
        ]
        # The first-home and property-purchase flags; the TV licence inputs
        # are tv_licence_holding's (microcosm#2040).
        assert [op.kind for op in stages["frs_household_draws"].operations] == [
            "assign_binary_from_rate",
            "assign_binary_from_rate",
            # The stored Warm Home Discount receipt draw (microcosm#1815).
            "assign_uniform_draw",
        ]
        assert [op.kind for op in stages["area_brma"].operations] == [
            "materialize_rules_engine_predictors",
            "assign_area_brma",
        ]
        assert [op.kind for op in stages["was_wealth"].operations] == [
            "derive",
            # The round-8 donor to calendar 2024 before the fit (#2161).
            "age_donor_columns",
            "materialize_rules_engine_predictors",
            "fit_weighted_qrf_chain",
            # microcosm#931: the area home values, inside the chain.
            "localise_main_residence_value",
            "fold_into",
            "support_clip",
            "allocate_within_group_waterfall",
            "record_mass_conservation_receipt",
        ]
        assert [op.kind for op in stages["was_lisa"].operations] == [
            "verify_vendored_fact_resource",
            "clean_was_lisa_donor",
            "age_donor_columns",
            "materialize_rules_engine_predictors",
            "impute_lifetime_isa_ownership",
            "anchor_lifetime_isa_ownership",
            "impute_lifetime_isa_balance",
            "support_clip",
            "cap_lifetime_isa_to_financial_wealth",
            "aggregate_person_to_household",
            "record_mass_conservation_receipt",
        ]
        assert [op.kind for op in stages["regional_property_uprating"].operations] == [
            "uprate_to_regional_reference",
            "record_mass_conservation_receipt",
        ]
        assert [op.kind for op in stages["nts_bus_travel"].operations] == [
            "clean_nts_travel_tables",
            "materialize_rules_engine_predictors",
            "impute_bus_use_band",
            "assign_trips_from_band_means",
            "assign_bus_pass_eligibility",
            "support_clip",
            "record_mass_conservation_receipt",
        ]
        assert [op.kind for op in stages["lcfs_consumption"].operations] == [
            "derive",
            "age_donor_columns",
            "iterative_proportional_fit",
            "assign_binary_from_rate",
            "materialize_rules_engine_predictors",
            "draw_budget_and_mix",
            "support_clip",
            "impute_lcfs_flag",
            "impute_lcfs_flag",
            "iterative_proportional_fit",
            "price_domestic_energy",
            "price_bus_journeys",
            "fold_into",
            "zero_when_false",
            "redraw_zero_road_fuel",
            "level_road_fuel",
            "recompose_from_remainder",
            "top_up_gambling_participation",
            "level_excise_quantities",
            "assign_car_attributes_from_nts",
            "record_mass_conservation_receipt",
        ]
        assert [op.kind for op in stages["etb_vat"].operations] == [
            "derive",
            # The donor's disposable income to the base year (microcosm#1164).
            "age_donor_columns",
            "materialize_rules_engine_predictors",
            "fit_weighted_qrf",
            "support_clip",
            "record_mass_conservation_receipt",
        ]
        assert [op.kind for op in stages["etb_services"].operations] == [
            "derive",
            "age_donor_columns",
            "materialize_rules_engine_predictors",
            "fit_weighted_qrf_chain",
            "support_clip",
            "price_bus_support",
            "compute_ratio",
            "allocate_per_capita_from_cell_table",
            "record_mass_conservation_receipt",
        ]
        assert [op.kind for op in stages["frs_hmrc_spine_leaves"].operations] == [
            "retain_adjudicated_frs_hmrc_leaves",
            "draw_employer_pension_contributions_from_rate_bands",
        ]
        assert [op.kind for op in stages["spi_support_channel"].operations] == [
            "stack_zero_weight_donors",
            "gate_zero_weight_strata",
            "allocate_zero_weight_prior_mass",
        ]
        assert [op.kind for op in stages["hmrc_spi_income_spine"].operations] == [
            "verify_pinned_hmrc_source_pair",
            "strict_read_private_table",
            "draw_spi_donor_ages_by_population",
            "fit_weighted_qrf_stage1",
            "redraw_dominant_spi_identity_draws",
            "resample_band_donor_leaves",
            "floor_spi_employment_pay_at_minimum_wage",
            "fit_weighted_qrf_stage2",
            "zero_pension_age_reports_below_state_pension_age",
            "materialize_hmrc_income_bands_fail_closed",
            "classify_hmrc_income_facts_with_reviewed_fences",
            "gate_distributional_effective_mass",
        ]
        assert [op.kind for op in stages["uc_reporter_redraw"].operations] == [
            "derive",
            "materialize_rules_engine_predictors",
            "aggregate_person_to_benunit",
            "redraw_spi_reported_uc",
        ]
        assert [op.kind for op in stages["uc_capital_coherence"].operations] == [
            "aggregate_person_to_benunit",
            "redraw_spi_reporter_capital",
            "derive",
        ]
        assert [op.kind for op in stages["uc_deduction_attributes"].operations] == [
            "assign_uniform_draw",
            "assign_uniform_draw",
            "map_uniform_to_banded_rate",
            "map_uniform_to_categorical",
        ]
        assert [op.kind for op in stages["cgt_incidence_clone"].operations] == [
            "clone_records",
            "draw_capital_gains_prior_from_banded_quantiles",
        ]
        assert [op.kind for op in stages["cgt_support_split"].operations] == [
            "split_top_wealth_support_households"
        ]
        assert [op.kind for op in stages["spi_income_band_donors"].operations] == [
            "stack_income_band_donor_households"
        ]
        assert stages["spi_income_band_donors"].outputs == (
            "household_is_spi_income_band_donor",
            "spi_income_band_donor_lower_bound",
            "person_is_spi_income_band_carrier",
        )
        # The reserved copies join the synthetic channel, so the stage
        # rewrites the support channel's lineage cells on its new rows.
        assert stages["spi_income_band_donors"].rewrites == (
            "household_is_spi_synthetic",
            "person_support_channel",
            "person_support_clone_index",
            "person_source_id",
            "benunit_support_channel",
            "benunit_support_clone_index",
            "benunit_source_id",
            "household_support_channel",
            "household_support_clone_index",
            "household_source_id",
        )
        assert [op.kind for op in stages["hmrc_cgt_gains_spine"].operations] == [
            "verify_vendored_fact_resource",
            "taxable_income_proxy",
            "rake_allocation_targets",
            "rank_preserving_allocation",
            "within_band_draws",
            "sub_aea_remainder",
            "record_mass_conservation_receipt",
            "classify_cgt_band_facts_with_reviewed_fence",
        ]
        assert [op.kind for op in stages["salary_sacrifice"].operations] == [
            "verify_vendored_fact_resource",
            "fit_weighted_qrf",
            "convert_donors_to_target_stock",
            "convert_bonuses_to_bonus_sacrifice",
        ]
        assert [op.kind for op in stages["student_loans"].operations] == [
            "assign_student_loan_plan_cohorts",
            "top_up_to_stock",
            "top_up_to_stock",
            # The balance moves to the borrowers (microcosm#1095 B9).
            "derive",
        ]

    def test_engine_predictor_and_rewrite_constants_match_manifest(self) -> None:
        from microcosm.build.uk_runtime.etb_services import (
            UK_ETB_SERVICES_OUTPUT_COLUMNS,
        )
        from microcosm.build.uk_runtime.etb_vat import (
            UK_ETB_FAMILY_ROLE_COUNTS,
            UK_ETB_VAT_ENGINE_PREDICTORS,
            UK_ETB_VAT_PREDICTORS,
        )
        from microcosm.build.uk_runtime.frs_brma import UK_BRMA_PREDICTORS
        from microcosm.build.uk_runtime.frs_education_grants import (
            DISABLED_STUDENTS_ALLOWANCE_ELIGIBILITY_VARIABLES,
            FRS_EDUCATION_GRANT_REWRITES,
            UK_EDUCATION_GRANT_CAPACITY_PREDICTORS,
        )
        from microcosm.build.uk_runtime.frs_legacy_proxies import (
            UK_LEGACY_PROXY_PREDICTORS,
        )
        from microcosm.build.uk_runtime.frs_take_up import (
            UK_TAKE_UP_ANCHOR_AGGREGATES,
        )
        from microcosm.build.uk_runtime.lcfs_consumption import (
            UK_LCFS_COICOP_DIVISION_COLUMNS,
            UK_LCFS_CONSUMPTION_ENGINE_PREDICTORS,
            UK_LCFS_CONSUMPTION_OUTPUT_COLUMNS,
            UK_LCFS_CONSUMPTION_PREDICTORS,
            UK_LCFS_CONSUMPTION_TARGET_COLUMNS,
            UK_LCFS_EXCISE_DECLARED_OUTPUTS,
            UK_LCFS_EXCISE_GAMBLING_OUTPUTS,
            UK_LCFS_EXCISE_SHARES,
        )
        from microcosm.build.uk_runtime.uc_reporter_redraw import (
            UC_REPORTER_AGGREGATES,
            UC_REPORTER_PREDICTORS,
            UC_REPORTER_SCREEN_VARIABLES,
        )
        from microcosm.build.uk_runtime.was_wealth import (
            UK_WAS_WEALTH_ENGINE_PREDICTORS,
            UK_WAS_WEALTH_PREDICTORS,
        )

        spec = load_country_spec("uk")
        stages = {stage.stage: stage for stage in spec.sources.stages}

        legacy_predictors = (
            stages["frs_legacy_proxies"].operations[1].parameters["predictors"]
        )
        grant_predictors = (
            stages["frs_education_grant_split"].operations[0].parameters["predictors"]
        )
        dsa_predictors = (
            stages["frs_education_grant_split"].operations[1].parameters["predictors"]
        )
        assert tuple(legacy_predictors) == UK_LEGACY_PROXY_PREDICTORS
        assert tuple(grant_predictors) == UK_EDUCATION_GRANT_CAPACITY_PREDICTORS
        assert tuple(dsa_predictors) == (
            DISABLED_STUDENTS_ALLOWANCE_ELIGIBILITY_VARIABLES
        )
        assert (
            stages["frs_education_grant_split"].rewrites == FRS_EDUCATION_GRANT_REWRITES
        )
        assert (
            stages["frs_take_up"].operations[0].parameters["aggregates"]
            == UK_TAKE_UP_ANCHOR_AGGREGATES
        )
        reporter = stages["uc_reporter_redraw"]
        assert (
            tuple(reporter.operations[1].parameters["predictors"])
            == UC_REPORTER_SCREEN_VARIABLES
        )
        assert reporter.operations[2].parameters["aggregates"] == UC_REPORTER_AGGREGATES
        assert (
            tuple(reporter.operations[3].parameters["predictors"])
            == UC_REPORTER_PREDICTORS
        )
        assert (
            tuple(stages["area_brma"].operations[0].parameters["predictors"])
            == UK_BRMA_PREDICTORS
        )
        assert (
            tuple(stages["was_wealth"].operations[2].parameters["predictors"])
            == UK_WAS_WEALTH_ENGINE_PREDICTORS
        )
        assert (
            tuple(stages["was_wealth"].operations[3].parameters["predictors"])
            == UK_WAS_WEALTH_PREDICTORS
        )
        lcfs = stages["lcfs_consumption"]
        lcfs_ops = {op.kind: op for op in lcfs.operations}
        assert "bridge_donor_column_via_qrf" not in lcfs_ops
        assert (
            tuple(
                lcfs_ops["materialize_rules_engine_predictors"].parameters["predictors"]
            )
            == UK_LCFS_CONSUMPTION_ENGINE_PREDICTORS
        )
        assert (
            tuple(lcfs_ops["draw_budget_and_mix"].parameters["predictors"])
            == UK_LCFS_CONSUMPTION_PREDICTORS
        )
        # The spend targets, then the excise shares, which are scratch and no
        # output (microcosm#1359); the budget is the twelve COICOP divisions
        # each household's mix is scaled to (microcosm#1717).
        assert tuple(lcfs_ops["draw_budget_and_mix"].parameters["targets"]) == (
            *UK_LCFS_CONSUMPTION_TARGET_COLUMNS,
            *UK_LCFS_EXCISE_SHARES,
        )
        assert tuple(lcfs_ops["draw_budget_and_mix"].parameters["budget"]) == (
            UK_LCFS_COICOP_DIVISION_COLUMNS
        )
        assert not set(UK_LCFS_EXCISE_SHARES) & set(UK_LCFS_CONSUMPTION_OUTPUT_COLUMNS)
        # The rake's kWh are outputs the draw never gives: the stage keeps
        # the kWh it priced the spend from.
        assert UK_LCFS_CONSUMPTION_OUTPUT_COLUMNS == (
            *UK_LCFS_CONSUMPTION_TARGET_COLUMNS,
            "has_fuel_consumption",
            "uses_energy_prepayment_meter",
            # The licence gate's probability, which tv_licence_holding draws
            # the TV licence inputs from (microcosm#2040).
            "tv_licence_holding_probability",
            "electricity_kwh",
            "gas_kwh",
            *UK_LCFS_EXCISE_DECLARED_OUTPUTS,
        )
        assert not {"electricity_kwh", "gas_kwh"} & set(
            lcfs_ops["draw_budget_and_mix"].parameters["targets"]
        )
        # The declared excise step writes exactly those inputs: its quantity
        # outputs, its draught shares and every gambling base.
        excise = lcfs_ops["level_excise_quantities"].parameters
        assert {
            *excise["outputs"],
            *excise["draught_shares"],
            *UK_LCFS_EXCISE_GAMBLING_OUTPUTS,
        } == set(UK_LCFS_EXCISE_DECLARED_OUTPUTS)
        assert (
            tuple(stages["etb_vat"].operations[2].parameters["predictors"])
            == UK_ETB_VAT_ENGINE_PREDICTORS
        )
        assert (
            tuple(stages["etb_vat"].operations[3].parameters["predictors"])
            == UK_ETB_VAT_PREDICTORS
        )
        from microcosm.build.uk_runtime.etb_services import (
            UK_ETB_SERVICES_EDUCATION_COUNTS,
            UK_ETB_SERVICES_ENGINE_VARIABLES,
        )

        assert (
            tuple(stages["etb_services"].operations[2].parameters["predictors"])
            == UK_ETB_SERVICES_ENGINE_VARIABLES
        )
        assert set(
            stages["etb_services"].operations[2].parameters["derived_predictors"]
        ) == {*UK_ETB_SERVICES_EDUCATION_COUNTS, *UK_ETB_FAMILY_ROLE_COUNTS}
        assert (
            tuple(stages["etb_services"].operations[3].parameters["targets"])
            == UK_ETB_SERVICES_OUTPUT_COLUMNS[:3]
        )
        rate_keys = [
            op.parameters["rate_key"]
            for stage_name in (
                "frs_take_up",
                "frs_person_draws",
                "frs_household_draws",
            )
            for op in stages[stage_name].operations
            if "rate_key" in op.parameters
        ]
        assert rate_keys == [
            "child_benefit",
            "child_benefit_opts_out_rate",
            "pension_credit",
            "universal_credit",
            "tax_free_childcare",
            "extended_childcare",
            "universal_childcare",
            "targeted_childcare",
            "extended_childcare_age_0_usage",
            "extended_childcare_age_1_usage",
            "marriage_allowance",
            "apprentice_stock_19_to_24",
            "first_time_buyer_rate",
            "property_purchase_rate",
        ]
        # The TV licence rates level the LCFS licence gate after Pension
        # Credit take-up instead of drawing two independent flags here
        # (microcosm#2040).
        assert [
            (op.parameters["required_rate_key"], op.parameters["evasion_rate_key"])
            for op in stages["tv_licence_holding"].operations
            if op.kind == "level_tv_licence_holding"
        ] == [("tv_licence_required_rate", "tv_licence_evasion_rate")]
        scp_bands = stages["frs_person_draws"].operations[1].parameters["bands"]
        assert [band["rate_key"] for band in scp_bands] == [
            "scp_under_6",
            "scp_6_plus",
        ]

    def test_every_e4_stochastic_operation_declares_integer_seed(self) -> None:
        spec = load_country_spec("uk")
        stages = {stage.stage: stage for stage in spec.sources.stages}
        for stage_name in E4_STAGE_NAMES:
            for operation in stages[stage_name].operations:
                if operation.kind in {
                    "assign_binary_with_anchored_residual",
                    "assign_binary_from_rate",
                    "assign_binary_from_banded_rates",
                    "assign_uniform_draw",
                    "assign_clipped_normal",
                    "sample_categorical_from_count_table",
                    "assign_area_brma",
                }:
                    assert isinstance(operation.parameters.get("seed"), int)

    def test_e5_tenure_strata_and_derived_totals_lockstep(self) -> None:
        from microcosm.build.uk_runtime.was_wealth import (
            UK_WAS_APPENDED_DRAWN_COLUMNS,
            UK_WAS_DERIVED_TOTALS,
            UK_WAS_DRAWN_ONLY_COLUMNS,
            UK_WAS_HOLDER_STRATA,
            UK_WAS_INTERNAL_COMPONENT_COLUMNS,
            UK_WAS_NET_FINANCIAL_LIABILITIES,
            UK_WAS_STRATIFIED_TARGETS,
            UK_WAS_TENURE_PREDICTORS,
            UK_WAS_WEALTH_OUTPUT_COLUMNS,
            UK_WAS_WEALTH_PREDICTORS,
        )

        spec = load_country_spec("uk")
        stages = {stage.stage: stage for stage in spec.sources.stages}
        qrf = stages["was_wealth"].operations[3]

        assert qrf.kind == "fit_weighted_qrf_chain"
        assert tuple(qrf.parameters["predictors"]) == UK_WAS_WEALTH_PREDICTORS
        # Tenure enters every segment as the four-way flags (microcosm#1063);
        # the engine's is_renting, which omits housing-association renters, is
        # no predictor of the stage.
        assert set(UK_WAS_TENURE_PREDICTORS) <= set(qrf.parameters["predictors"])
        assert "is_renting" not in qrf.parameters["predictors"]
        assert "debt_segment_predictors" not in qrf.parameters
        assert {
            target: tuple(categories)
            for target, categories in qrf.parameters["stratified_targets"].items()
        } == dict(UK_WAS_STRATIFIED_TARGETS)
        declared = {
            total: tuple(components)
            for total, components in qrf.parameters["derived_totals"].items()
        }
        assert declared.pop("net_financial_wealth") == (
            "gross_financial_wealth",
            *(f"-{column}" for column in UK_WAS_NET_FINANCIAL_LIABILITIES),
        )
        assert declared == dict(UK_WAS_DERIVED_TOTALS)
        assert tuple(qrf.parameters["internal_components"]) == (
            UK_WAS_INTERNAL_COMPONENT_COLUMNS
        )
        # The chain order names every output and every drawn-only column (the
        # internal components, the dropped share-like component and the
        # main-residence mortgage) exactly once, then the appended draws in
        # chain order (microcosm#1095).
        order = list(qrf.parameters["chain_order"])
        assert sorted(order[: -len(UK_WAS_APPENDED_DRAWN_COLUMNS)]) == sorted(
            {*UK_WAS_WEALTH_OUTPUT_COLUMNS, *UK_WAS_DRAWN_ONLY_COLUMNS}
        )
        assert tuple(order[-len(UK_WAS_APPENDED_DRAWN_COLUMNS) :]) == (
            UK_WAS_APPENDED_DRAWN_COLUMNS
        )
        assert dict(qrf.parameters["holder_strata"]) == dict(UK_WAS_HOLDER_STRATA)

    def test_e5_qrf_operation_declares_integer_seed(self) -> None:
        spec = load_country_spec("uk")
        stages = {stage.stage: stage for stage in spec.sources.stages}

        qrf = stages["was_wealth"].operations[3]

        assert qrf.kind == "fit_weighted_qrf_chain"
        assert qrf.parameters["seed"] == 0

    def test_e6_declared_seed_lockstep(self) -> None:
        spec = load_country_spec("uk")
        stages = {stage.stage: stage for stage in spec.sources.stages}

        lcfs_seeded = {
            op.kind: op.parameters["seed"]
            for op in stages["lcfs_consumption"].operations
            if "seed" in op.parameters
        }
        assert lcfs_seeded == {
            "assign_binary_from_rate": 0,
            "draw_budget_and_mix": 0,
            "price_domestic_energy": 0,
            # The road-fuel incidence redraw (microcosm#1113).
            "redraw_zero_road_fuel": 0,
            # The prepayment-meter and TV licence flags (microcosm#1110,
            # microcosm#2040).
            "impute_lcfs_flag": 0,
            # The gambling participation top-up (microcosm#1359).
            "top_up_gambling_participation": 0,
            # The vehicle excise duty inputs' car draws (microcosm#1095 B3).
            "assign_car_attributes_from_nts": 0,
        }
        assert stages["etb_vat"].operations[3].parameters["seed"] == 0
        assert stages["etb_vat"].operations[3].parameters["salt"] == "etb_vat"
        assert stages["etb_services"].operations[3].parameters["seed"] == 0
        # The TV licence draw keeps the LCFS licence step's streams, and that
        # step, which now stores its gate's probability, declares no salt of
        # its own (microcosm#2040).
        level = stages["tv_licence_holding"].operations[1].parameters
        assert (level["seed"], level["salt"]) == (0, "lcfs_tv_licence")
        assert [
            op.parameters.get("salt")
            for op in stages["lcfs_consumption"].operations
            if op.kind == "impute_lcfs_flag"
        ] == ["lcfs_prepayment_meter", None]

    def test_e7_declared_seed_lockstep(self) -> None:
        spec = load_country_spec("uk")
        stages = {stage.stage: stage for stage in spec.sources.stages}

        assert stages["spi_support_channel"].operations[0].parameters["seed"] == 42
        # The share's inclusion uniforms are keyed under their own salt
        # (microcosm#931).
        assert (
            stages["spi_support_channel"].operations[0].parameters["salt"]
            == "spi_support_channel:inclusion"
        )
        assert stages["hmrc_spi_income_spine"].operations[3].parameters["seed"] == 42
        # The reserved carriers' resample draws at stage seed + 2 (PolicyEngine/chronicle#280 lane).
        assert stages["hmrc_spi_income_spine"].operations[5].parameters["seed"] == 44
        assert stages["hmrc_spi_income_spine"].operations[7].parameters["seed"] == 43
        # The donor age draw, the dominant-draw redraw, the employment pay
        # floor and the State Pension age guard take no seed of their own:
        # ages draw on the stage-1 seed, the redraw on it under its own salt
        # (microcosm#1765), the floor and the guard are deterministic
        # (microcosm#1069).
        assert "seed" not in stages["hmrc_spi_income_spine"].operations[2].parameters
        assert "seed" not in stages["hmrc_spi_income_spine"].operations[4].parameters
        assert "seed" not in stages["hmrc_spi_income_spine"].operations[6].parameters
        assert "seed" not in stages["hmrc_spi_income_spine"].operations[8].parameters
        assert stages["spi_income_band_donors"].operations[0].parameters["seed"] == 3
        assert stages["uc_reporter_redraw"].operations[3].parameters["seed"] == 44
        assert stages["uc_capital_coherence"].operations[1].parameters["seed"] == 0

    def test_e8_declared_seed_lockstep(self) -> None:
        stages = load_country_spec("uk").sources.stage_map()

        assert stages["cgt_incidence_clone"].operations[1].parameters["seed"] == 0
        # The support splits key their walks' tie-breaks under a seed and salt
        # of their own, and the receipts walk under its walk seed and a tie
        # salt (microcosm#931); before, the splits declared neither.
        for stage, salt in (
            ("cgt_support_split", "cgt_support_split:wealth_tie"),
            ("high_value_home_support", "high_value_home_support:value_tie"),
        ):
            parameters = stages[stage].operations[0].parameters
            assert (parameters["seed"], parameters["salt"]) == (0, salt)
        (receipts,) = [
            operation
            for operation in stages["property_components"].operations
            if operation.kind == "allocate_property_rental_income"
        ]
        assert receipts.parameters["walk_seed"] == 0
        assert receipts.parameters["tie_salt"] == "allocate_property_rental_income:tie"
        assert (
            stages["hmrc_cgt_gains_spine"].operations[4].parameters["seed_base"] == 552
        )
        assert stages["salary_sacrifice"].operations[1].parameters["seed"] == 42
        assert stages["salary_sacrifice"].operations[2].parameters["seed"] == 2024
        assert stages["salary_sacrifice"].operations[3].parameters["seed"] == 2024
        assert [
            operation.parameters["seed"]
            for operation in stages["student_loans"].operations[1:3]
        ] == [42, 42]
        # The balance re-split is deterministic (microcosm#1095 B9).
        assert "seed" not in stages["student_loans"].operations[3].parameters

    def test_e9_declared_seed_lockstep(self) -> None:
        from microcosm.build.uk_runtime.uc_deduction_attributes import (
            UK_UC_DEDUCTION_ATTRIBUTES_DECLARED_SEEDS,
        )

        stage = load_country_spec("uk").sources.stage_map()["uc_deduction_attributes"]
        declared = {
            operation.parameters["output"]: operation.parameters["seed"]
            for operation in stage.operations
            if operation.kind == "assign_uniform_draw"
        }

        assert declared == UK_UC_DEDUCTION_ATTRIBUTES_DECLARED_SEEDS

    def test_full_uk_source_stage_plan_compiles_with_e4_stages(self) -> None:
        spec = load_country_spec("uk")
        implementations = {name: _identity for name in UK_SOURCE_STAGE_NAMES}

        driver_stage_names = tuple(_uk_graph_stage_names(spec))
        plan = country_stage_plan(spec, implementations, stage_names=driver_stage_names)

        assert [stage.name for stage in plan.stages] == list(driver_stage_names)

    def test_internal_disability_carriers_stay_out_of_export_registers(self) -> None:
        from microcosm.build.uk_runtime.frs_disability import (
            UK_INTERNAL_DISABILITY_REPORTED_COLUMNS,
        )
        from microcosm.build.uk_runtime.release_input_coverage import (
            uk_release_input_coverage_required_columns,
        )
        from microcosm.build.uk_runtime.terminal_gates import (
            UK_ALLOWED_EXTRA_EXPORT_COLUMNS,
        )

        gates = _load_json(UK_PACKAGE / "checks.json")
        export_gate = next(
            gate for gate in gates["checks"] if gate["id"] == "uk_export_surface"
        )
        allowed_extra = set(export_gate["parameters"]["allowed_extra_columns"])
        allowed_extra.update(UK_ALLOWED_EXTRA_EXPORT_COLUMNS)
        required = uk_release_input_coverage_required_columns()

        for column in UK_INTERNAL_DISABILITY_REPORTED_COLUMNS:
            assert f"person.{column}" not in allowed_extra
            assert column not in required

    def test_stage2_outputs_are_backed_by_runtime_written_columns(self) -> None:
        from microcosm.build.uk_runtime.spi_support import (
            SPI_HMRC_DERIVED_AUXILIARY_COLUMNS,
            SPI_HMRC_QRF_AUXILIARY_COLUMNS,
            SPI_INCOME_IMPUTATION_COLUMNS,
            SPI_PROPERTY_FINANCE_COSTS_COLUMN,
        )

        spec = load_country_spec("uk")
        stages = {stage.stage: stage for stage in spec.sources.stages}
        stage2 = stages["hmrc_spi_income_spine"]
        written = (
            set(SPI_INCOME_IMPUTATION_COLUMNS)
            | set(SPI_HMRC_QRF_AUXILIARY_COLUMNS)
            | set(SPI_HMRC_DERIVED_AUXILIARY_COLUMNS)
            | {SPI_PROPERTY_FINANCE_COSTS_COLUMN}
        )
        # The narrow PAY+EPB+TAXTERM employment input is written on SPI rows
        # by the stage even though the QRF output surface excludes it.
        written.add("employment_income")
        # The rows stage 1 drew, flagged for the stages that tell tape-concept
        # rows from FRS-concept ones (microcosm#840).
        from microcosm.build.uk_runtime.spi_income import SPI_INCOME_RECIPIENT_COLUMN

        written.add(SPI_INCOME_RECIPIENT_COLUMN)
        unbacked = [name for name in stage2.outputs if name not in written]
        assert unbacked == [], (
            "Declared outputs with no named runtime written-column constant "
            f"backing them: {unbacked}. Either the manifest declares a "
            "concept instead of a persisted column, or the runtime constant "
            "moved without the manifest following."
        )


def test_every_column_writing_stage_declares_the_receipt_its_module_records() -> None:
    """One source of truth per stage: the manifest's receipt reason is the
    module constant the transform appends (the gate matches on the string)."""
    from microcosm.build.uk_runtime.etb_services import (
        UK_ETB_SERVICES_MASS_CONSERVATION_REASON,
    )
    from microcosm.build.uk_runtime.etb_vat import UK_ETB_VAT_MASS_CONSERVATION_REASON
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_CONSUMPTION_MASS_CONSERVATION_REASON,
    )
    from microcosm.build.uk_runtime.regional_uprating import (
        UK_REGIONAL_PROPERTY_UPRATING_MASS_CONSERVATION_REASON,
    )
    from microcosm.build.uk_runtime.spine_council_tax import (
        UK_COUNCIL_TAX_LOCALISE_MASS_CONSERVATION_REASON,
    )
    from microcosm.build.uk_runtime.was_lisa import (
        UK_WAS_LISA_MASS_CONSERVATION_REASON,
    )
    from microcosm.build.uk_runtime.was_wealth import (
        UK_WAS_WEALTH_MASS_CONSERVATION_REASON,
    )

    spec = load_country_spec("uk")
    assert spec.sources is not None
    stages = spec.sources.stage_map()
    expected = {
        "council_tax_localise": UK_COUNCIL_TAX_LOCALISE_MASS_CONSERVATION_REASON,
        "was_wealth": UK_WAS_WEALTH_MASS_CONSERVATION_REASON,
        "was_lisa": UK_WAS_LISA_MASS_CONSERVATION_REASON,
        "regional_property_uprating": (
            UK_REGIONAL_PROPERTY_UPRATING_MASS_CONSERVATION_REASON
        ),
        "lcfs_consumption": UK_LCFS_CONSUMPTION_MASS_CONSERVATION_REASON,
        "etb_vat": UK_ETB_VAT_MASS_CONSERVATION_REASON,
        "etb_services": UK_ETB_SERVICES_MASS_CONSERVATION_REASON,
    }
    for stage_name, reason in expected.items():
        receipts = [
            op
            for op in stages[stage_name].operations
            if op.kind == "record_mass_conservation_receipt"
        ]
        assert len(receipts) == 1, stage_name
        assert receipts[0].parameters["reason"] == reason, stage_name
        assert receipts[0].parameters["entity"] == "household", stage_name
        assert receipts[0].parameters["declared_factor"] == 1.0, stage_name
    assert len(set(expected.values())) == len(expected)
