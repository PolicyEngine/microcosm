"""The committed spine acceptance receipt binds to the production plan.

microcosm#771: the previous acceptance evidence quietly described a 24-stage
build after the plan had grown to 25. This binder makes that class of drift a
CI failure. The #828/#832/#685 insertions and the #785, SPI-first and #931
clone-first reorders are
deliberately pending their licensed re-mints, so the historical receipt stays truthful while the
test composes only those reviewed transformations. Each transformation pins
the receipt state it expects and must be deleted when that re-mint lands.
"""

from __future__ import annotations

import json
from importlib.resources import files

from microcosm.build.country_spec import load_country_spec
from microcosm.build.uk_runtime.graph import uk_spine_graph
from microcosm.graph import compile_graph


def _receipt() -> dict:
    return json.loads(
        files("microcosm.build.uk")
        .joinpath("spine_candidate_acceptance.json")
        .read_text()
    )


def _production_graph_stage_names() -> tuple[str, ...]:
    spec = load_country_spec("uk")
    assert spec.sources is not None
    declared = {stage.stage for stage in spec.sources.stages}
    compiled = compile_graph(uk_spine_graph(spec))
    return tuple(node_id for node_id in compiled.order if node_id in declared)


def _apply_pending_roster_transformations(
    accepted_roster: tuple[str, ...],
) -> tuple[str, ...]:
    roster = list(accepted_roster)

    # #832 I5: both UC insertions are one pending receipt transformation.
    assert "uc_reporter_redraw" not in roster
    assert "uc_capital_coherence" not in roster
    cgt_index = roster.index("cgt_incidence_clone")
    roster[cgt_index:cgt_index] = [
        "uc_reporter_redraw",
        "uc_capital_coherence",
    ]

    # #685 (E9) re-mint pending: the UC deduction attributes stage runs
    # directly after the capital-coherence stage.
    assert "uc_deduction_attributes" not in roster
    roster.insert(roster.index("uc_capital_coherence") + 1, "uc_deduction_attributes")

    # #785 L3: the historical receipt still has age_tail at the spine tail.
    assert roster[-1] == "age_tail"
    roster.remove("age_tail")
    roster.insert(1, "age_tail")

    # #791 re-mint pending: the relationship-grid stage runs right after the
    # final age is fixed.
    assert "frs_relationships" not in roster
    roster.insert(roster.index("age_tail") + 1, "frs_relationships")

    # #725 re-mint pending: the asset-type stage classifies the redrawn
    # gains right after the amounts stage.
    assert "hmrc_cgt_asset_type_spine" not in roster
    roster.insert(roster.index("hmrc_cgt_gains_spine") + 1, "hmrc_cgt_asset_type_spine")

    # #970 re-mint pending: the incidence anchor moves non-liable clone mass
    # back to the originals right after the asset-type stage.
    assert "cgt_incidence_anchor" not in roster
    roster.insert(roster.index("hmrc_cgt_asset_type_spine") + 1, "cgt_incidence_anchor")
    # #1045 re-mint pending: the band-donor stack is retired and the support
    # split runs right before the incidence clone.
    assert "cgt_support_split" not in roster
    roster.remove("cgt_band_donors")
    roster.insert(roster.index("cgt_incidence_clone"), "cgt_support_split")
    # #930 re-mint pending: the NTS bus-travel stage imputes the journeys the
    # consumption stage prices, so it runs right before lcfs_consumption.
    assert "nts_bus_travel" not in roster
    roster.insert(roster.index("lcfs_consumption"), "nts_bus_travel")
    # PolicyEngine/chronicle#280 lane re-mint pending: the reserved income band donors run
    # right after the support channel and before the income draw.
    assert "spi_income_band_donors" not in roster
    roster.insert(roster.index("spi_support_channel") + 1, "spi_income_band_donors")
    # SPI-first re-mint pending: the SPI block moves from after etb_services to
    # right after frs_brma, so the donor imputations see the SPI rows.
    spi_block = [
        "frs_hmrc_spine_leaves",
        "spi_support_channel",
        "spi_income_band_donors",
        "hmrc_spi_income_spine",
    ]
    start = roster.index("frs_hmrc_spine_leaves")
    assert roster[start : start + len(spi_block)] == spi_block
    assert roster[start - 1] == "etb_services"
    del roster[start : start + len(spi_block)]
    brma = roster.index("frs_brma")
    roster[brma + 1 : brma + 1] = spi_block
    # Annual income re-mint pending: the descriptors of each adult's year are
    # read from the raw FRS tabs right after the HMRC leaves, before the SPI
    # channel clones the rows that carry them.
    assert "frs_annual_income_spells" not in roster
    roster.insert(roster.index("frs_hmrc_spine_leaves") + 1, "frs_annual_income_spells")
    # SPI housing shell re-mint pending: the SPI households' housing is imputed
    # from their own incomes right after the SPI income chain.
    assert "spi_housing_shell" not in roster
    roster.insert(roster.index("hmrc_spi_income_spine") + 1, "spi_housing_shell")
    # #1003 re-mint pending: the Lifetime ISA holdings read the was_wealth
    # household draws, so they run right after was_wealth.
    assert "was_lisa" not in roster
    roster.insert(roster.index("was_wealth") + 1, "was_lisa")
    # microcosm#1240 re-mint pending: the high-value home support copies run
    # on the uprated values, before the property components read them.
    assert "high_value_home_support" not in roster
    roster.insert(
        roster.index("regional_property_uprating") + 1, "high_value_home_support"
    )
    # microcosm#1106 re-mint pending: landlords' receipts and finance costs
    # follow the uprated rental property values.
    assert "property_components" not in roster
    roster.insert(roster.index("high_value_home_support") + 1, "property_components")
    # microcosm#1112's regional_home_values, never in the accepted roster,
    # retired before a re-mint (microcosm#931, part 2 below), so it takes no
    # pending insertion.
    assert "regional_home_values" not in roster
    # microcosm#1095 re-mint pending: the annual property purchases read the
    # uprated stocks after the support copies (uk-data#573).
    assert "property_purchases" not in roster
    roster.insert(roster.index("property_components") + 1, "property_purchases")
    # microcosm#1069 re-mint pending: the Pension Credit take-up redraw reads
    # the post-SPI incomes, so it runs right after UC capital coherence.
    assert "pension_credit_take_up" not in roster
    roster.insert(roster.index("uc_capital_coherence") + 1, "pension_credit_take_up")
    # microcosm#1095 re-mint pending: the Move to UC claim draw reads the final
    # legacy and UC receipts, after UC capital coherence (uk-data#534).
    assert "uc_legacy_closure_take_up" not in roster
    roster.insert(roster.index("uc_capital_coherence") + 1, "uc_legacy_closure_take_up")
    # microcosm#1334 re-mint pending: the Universal Credit redraw reads the
    # post-SPI awards right after UC capital coherence, before the Move to UC
    # claim draw reads would_claim_uc.
    assert "uc_take_up" not in roster
    roster.insert(roster.index("uc_capital_coherence") + 1, "uc_take_up")
    # microcosm#1095 (Y1) re-mint pending: the UC limited capability flags,
    # right before the Universal Credit redraw reads entitlement.
    assert "uc_limited_capability" not in roster
    roster.insert(roster.index("uc_capital_coherence") + 1, "uc_limited_capability")
    # B1 of microcosm#1710 re-mint pending: the UC housing costs element claim
    # flag, right after the limited capability flags and before the redraw
    # reads entitlement.
    assert "uc_housing_costs_claim" not in roster
    roster.insert(roster.index("uc_limited_capability") + 1, "uc_housing_costs_claim")
    # microcosm#1063 re-mint pending: the Child Benefit redraw reads the same
    # post-SPI incomes, right after the Pension Credit redraw.
    assert "child_benefit_take_up" not in roster
    roster.insert(roster.index("pension_credit_take_up") + 1, "child_benefit_take_up")
    # microcosm#2040 re-mint pending: the TV licence draw reads the redrawn
    # Pension Credit claims, right after the Pension Credit redraw.
    assert "tv_licence_holding" not in roster
    roster.insert(roster.index("pension_credit_take_up") + 1, "tv_licence_holding")
    # microcosm#1319 re-mint pending: the Carer's Allowance draw reads the
    # post-SPI earnings, right after salary_sacrifice, whose converted pay
    # its earnings test reads (microcosm#1095 B5).
    assert "carers_allowance_take_up" not in roster
    roster.insert(roster.index("salary_sacrifice") + 1, "carers_allowance_take_up")
    # microcosm#1095 re-mint pending: the SPI benefit pass runs after the last
    # UC report writer and before every UC, PC and CB consumer.
    assert "spi_benefit_coherence" not in roster
    roster.insert(roster.index("uc_reporter_redraw") + 1, "spi_benefit_coherence")
    # microcosm#1063 re-mint pending: the residential split carries the flag
    # as weight after the anchor, and the asset-type stage types its arms.
    assert "cgt_residential_split" not in roster
    roster.remove("hmrc_cgt_asset_type_spine")
    anchor = roster.index("cgt_incidence_anchor")
    roster[anchor + 1 : anchor + 1] = [
        "cgt_residential_split",
        "hmrc_cgt_asset_type_spine",
    ]
    # Re-mint pending: the copies' childcare re-draw runs after every copy
    # stage, before the private-school attendance.
    assert "childcare_copy_take_up" not in roster
    roster.append("childcare_copy_take_up")
    # microcosm#1095 re-mint pending: the stored private-school attendance
    # follows the copies' childcare re-draw.
    assert "private_school_attendance" not in roster
    roster.append("private_school_attendance")
    # microcosm#1415 re-mint pending: the ISA subscriptions follow it.
    assert "isa_subscriptions" not in roster
    roster.append("isa_subscriptions")
    # PolicyEngine/uk-autumn-budget-dashboard-2026#316 re-mint pending: the
    # company cars follow the SPI income stage, whose pay they carve.
    assert "company_cars" not in roster
    roster.insert(roster.index("hmrc_spi_income_spine") + 1, "company_cars")
    # Stage 1 re-mint pending: store the pension split after the SPI redraw.
    assert "state_pension_split" not in roster
    roster.insert(roster.index("company_cars"), "state_pension_split")
    # microcosm#1490 re-mint pending: the employment shell redraws the drawn
    # rows' occupation from the pay the company cars carve.
    assert "spi_employment_shell" not in roster
    roster.insert(roster.index("company_cars") + 1, "spi_employment_shell")
    # microcosm#1490 re-mint pending: the APS sub-major group is drawn within
    # the major group the employment shell settles.
    assert "aps_occupation" not in roster
    roster.insert(roster.index("spi_employment_shell") + 1, "aps_occupation")
    # microcosm#1095 (P1) re-mint pending: the PIP points run just before
    # the self-employed's gross receipts.
    assert "pip_points" not in roster
    roster.append("pip_points")
    # microcosm#1428 re-mint pending: the self-employed's gross receipts run
    # after the PIP points.
    assert "trading_allowance_receipts" not in roster
    roster.append("trading_allowance_receipts")
    # microcosm#931 re-mint pending: the HMRC leaves and the annual income
    # spells, which read the raw FRS tabs by raw person id, move ahead of the
    # draws, and the geographic clones and their keys follow them, so the
    # draws run on every clone.
    assert "geographic_expand" not in roster
    assert "geographic_identity" not in roster
    raw_tab_readers = ["frs_hmrc_spine_leaves", "frs_annual_income_spells"]
    start = roster.index("frs_hmrc_spine_leaves")
    assert roster[start : start + len(raw_tab_readers)] == raw_tab_readers
    del roster[start : start + len(raw_tab_readers)]
    take_up = roster.index("frs_take_up")
    roster[take_up:take_up] = [
        *raw_tab_readers,
        "geographic_expand",
        "geographic_identity",
    ]
    # microcosm#931 re-mint pending, part 1 (the area stages): each clone's
    # area, local authority and fuel-relief flag after its key and before the
    # draws; area_brma in frs_brma's place; the SPI copies' own areas after
    # the housing shell, which draws the band they are drawn by (María's
    # ruling of 2026-11-25); the private rents after them. Part 2: the
    # main-residence localiser runs inside was_wealth and adds no stage, and
    # regional_home_values, whose England and Wales values it replaces, retired
    # with no pending insertion above.
    area_stages = ["atomic_area_assign", "local_authority", "rfdr"]
    added = [*area_stages, "area_brma", "spi_copy_areas", "private_rent"]
    assert not set(added) & set(roster)
    take_up = roster.index("frs_take_up")
    roster[take_up:take_up] = area_stages
    roster[roster.index("frs_brma")] = "area_brma"
    roster.insert(roster.index("spi_housing_shell") + 1, "spi_copy_areas")
    roster.insert(roster.index("spi_copy_areas") + 1, "private_rent")
    # microcosm#931 re-mint pending: the council tax at each household's local
    # authority, after the private rents and just before the WAS chain.
    assert "council_tax_localise" not in roster
    roster.insert(roster.index("private_rent") + 1, "council_tax_localise")
    # microcosm#1095 re-mint pending: the UC new-claimant draw runs last.
    assert "uc_new_claimant_draw" not in roster
    roster.append("uc_new_claimant_draw")
    # microcosm#1765 re-mint pending: the FRS year ager runs right after the
    # annual income spells and before the geographic clones.
    assert "frs_year_aging" not in roster
    roster.insert(roster.index("frs_annual_income_spells") + 1, "frs_year_aging")
    # microcosm#1765 re-mint pending: Scotland's bills are levelled once,
    # right after the ager.
    assert "scottish_council_tax_level" not in roster
    roster.insert(roster.index("frs_year_aging") + 1, "scottish_council_tax_level")
    return tuple(roster)


def test_receipt_roster_is_the_production_plan():
    receipt = _receipt()
    accepted_roster = tuple(receipt["candidate"]["stage_roster"])
    production_roster = _production_graph_stage_names()

    assert _apply_pending_roster_transformations(accepted_roster) == production_roster
    assert receipt["candidate"]["stage_count"] == len(accepted_roster)


def test_receipt_identity_and_verdicts_are_the_accepted_ones():
    receipt = _receipt()
    assert len(receipt["candidate"]["sha256"]) == 64
    assert int(receipt["candidate"]["entity_row_counts"]["household"]) == 52846
    assert receipt["twin"]["payload_identical"] is True
    ladder = receipt["identity_ladder"]
    assert set(ladder) == {"e4", "e5", "e6", "e7", "e8"}
    for check, row in ladder.items():
        assert row["identical_under_permutation"] is True, check
        assert row["matches_stored_columns"] is True, check
    # The historical spine-i receipt remains truthful. The #785 L3 re-mint
    # flips both fields to stage_time_disaggregated and deletes the matching
    # pending roster transformation above.
    assert ladder["e6"]["nhs_age_basis"] == "stage_time_top_coded"
    assert ladder["e8"]["donor_age_basis"] == "stage_time_top_coded"
    parity = receipt["strict_parity"]
    assert parity["verdict"] == "signed_parity"
    assert parity["unsigned_differences"] == 0
    assert parity["strict_failure"] is False
    assert parity["share_band"]["effective"] == parity["share_band"]["contract"]
    battery = receipt["spine_battery"]
    assert battery["blocked_at_phase"] is None
    assert battery["statuses"] == {"passed": 14}
    assert len(battery["report_sha256"]) == 64
