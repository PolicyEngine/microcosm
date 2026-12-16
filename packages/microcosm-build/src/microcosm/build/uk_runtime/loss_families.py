"""The UK's loss families: the rows that share one share of a calibration loss.

A register family groups rows by where they come from: one publication, one
set of tables. A loss family groups them by what they measure, so that one
topic takes one share of the loss however many tables publish it. A row's
loss family is its register family, unless :data:`UK_LOSS_FAMILIES` lists its
contract target under a loss family. The arithmetic is the shared
:func:`microcosm.calibrate.target_loss_rules.loss_families`: a row of a
declared family whose contract target is not listed is refused, so a new
target in the family is weighted only after review.

Only the loss weights read this declaration. The register family stays every
row's family everywhere else: source months, holds, exclusions, the support
floor, gates, diagnostics and the mass reason.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType

from microcosm.calibrate.target_loss_rules import loss_families

__all__ = ["UK_LOSS_FAMILIES", "UK_LOSS_FAMILY_SIZE_POWER", "uk_loss_families"]

#: DWP's Universal Credit family bundles eleven Stat-Xplore tables, so under
#: ``family_equal`` each of its composition rows weighed under 1/4,000 of the
#: objective and the solver gave them away. Its loss families follow what the
#: rows measure (María's ruling of 2026-11-25, microcosm#1710): what households
#: are paid (the award amount bands by family type), who claims (households in
#: total, by family type and by number of children, and people aged 16 to 21
#: and 22 to 24), and which elements they carry (the housing element by
#: tenure, with the single-row tables).
_UNIVERSAL_CREDIT: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "dwp_universal_credit_award_bands": (
            "dwp.uc.payment_distribution_single",
            "dwp.uc.payment_distribution_lone_parent",
            "dwp.uc.payment_distribution_couple_no_children",
            "dwp.uc.payment_distribution_couple_with_children",
        ),
        "dwp_universal_credit_composition": (
            "dwp.uc.households",
            "dwp.uc.households_single_no_children",
            "dwp.uc.households_single_with_children",
            "dwp.uc.households_couple_no_children",
            "dwp.uc.households_couple_with_children",
            "dwp.uc.households_children_1",
            "dwp.uc.households_children_2",
            "dwp.uc.households_children_3",
            "dwp.uc.households_children_4",
            "dwp.uc.people_aged_16_to_21",
            "dwp.uc.people_aged_22_to_24",
        ),
        "dwp_universal_credit_housing_and_single_tables": (
            "dwp.uc.households_housing_element_social_rented",
            "dwp.uc.households_housing_element_private_rented",
            "dwp.uc.households_lcwra_element",
            "dwp.uc.households_carer_element",
            "dwp.uc.households_childcare_element",
            "dwp.uc.households_with_deduction",
            "dwp.uc.scotland_households_child_under_1",
            "dwp.uc.people_aged_16_to_24_lcwra_element",
        ),
    }
)

#: HMRC's Survey of Personal Incomes family bundles the band tables of eight
#: income sources, about 200 rows in one family's share, so a row of one
#: source weighed far less than a row of a small family. Each source is a loss
#: family of its own: its amounts and counts by total income band and, for
#: employment and self-employment, its tables by self-employment income band.
_SPI_BY_SOURCE: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "hmrc_spi_employment_income": (
            "hmrc.spi.employment_income.amount_by_total_income_band",
            "hmrc.spi.employment_income.count_by_total_income_band",
            "hmrc.spi.employment_income.count_by_self_employment_income_band",
        ),
        "hmrc_spi_self_employment_income": (
            "hmrc.spi.self_employment_income.amount_by_total_income_band",
            "hmrc.spi.self_employment_income.count_by_total_income_band",
            "hmrc.spi.self_employment_income.amount_by_self_employment_income_band",
            "hmrc.spi.self_employment_income.count_by_self_employment_income_band",
        ),
        "hmrc_spi_dividend_income": (
            "hmrc.spi.dividend_income.amount_by_total_income_band",
            "hmrc.spi.dividend_income.count_by_total_income_band",
        ),
        "hmrc_spi_property_income": (
            "hmrc.spi.property_income.amount_by_total_income_band",
            "hmrc.spi.property_income.count_by_total_income_band",
        ),
        "hmrc_spi_private_pension_income": (
            "hmrc.spi.private_pension_income.amount_by_total_income_band",
            "hmrc.spi.private_pension_income.count_by_total_income_band",
        ),
        "hmrc_spi_state_pension": (
            "hmrc.spi.state_pension.amount_by_total_income_band",
            "hmrc.spi.state_pension.count_by_total_income_band",
        ),
        "hmrc_spi_savings_interest_income": (
            "hmrc.spi.savings_interest_income.amount_by_total_income_band",
            "hmrc.spi.savings_interest_income.count_by_total_income_band",
        ),
        "hmrc_spi_other_investment_income": (
            "hmrc.spi.other_investment_income.amount_by_total_income_band",
        ),
    }
)

#: Scotland's property-income taxpayers and amount (microcosm#1868), and the
#: 16 rows that split them by total income band (microcosm#1999), measure the
#: SPI's property source in one nation. They join the property-income loss
#: family. As a family of their own, the two totals alone took a whole
#: family's share, each about a hundred times an SPI row's weight.
_SCOTLAND_PROPERTY: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "hmrc_spi_property_income": (
            "hmrc.spi_scotland_property.taxpayers",
            "hmrc.spi_scotland_property.amount",
            "hmrc.spi_scotland_property.taxpayers_under_20000",
            "hmrc.spi_scotland_property.taxpayers_20000_to_30000",
            "hmrc.spi_scotland_property.taxpayers_30000_to_40000",
            "hmrc.spi_scotland_property.taxpayers_40000_to_50000",
            "hmrc.spi_scotland_property.taxpayers_50000_to_70000",
            "hmrc.spi_scotland_property.taxpayers_70000_to_100000",
            "hmrc.spi_scotland_property.taxpayers_100000_to_150000",
            "hmrc.spi_scotland_property.taxpayers_150000_and_over",
            "hmrc.spi_scotland_property.amount_under_20000",
            "hmrc.spi_scotland_property.amount_20000_to_30000",
            "hmrc.spi_scotland_property.amount_30000_to_40000",
            "hmrc.spi_scotland_property.amount_40000_to_50000",
            "hmrc.spi_scotland_property.amount_50000_to_70000",
            "hmrc.spi_scotland_property.amount_70000_to_100000",
            "hmrc.spi_scotland_property.amount_100000_to_150000",
            "hmrc.spi_scotland_property.amount_150000_and_over",
        ),
    }
)

#: The power of its row count that sizes a family's share under the UK's
#: ``*_sized`` rules (``size_power`` of the shared rules): a family of 200 rows
#: takes about 3.8 times the share of a one-row family, where an equal share
#: gives it the same and a uniform weighting 200 times. On the national
#: problem of December 2026, with the SPI split, it lowered the earlier rule's
#: objective at 1,500, 6,000 and 20,000 epochs; at 1,500, 12 loss families
#: fitted better than under the earlier equal shares and 2 a little worse. A
#: power of 0.5 lowered the mean error further but fitted 6 families worse,
#: the household composition rows most.
UK_LOSS_FAMILY_SIZE_POWER = 0.25

#: The reviewed UK declaration: for each register family it splits or
#: gathers, each loss family with the contract targets listed under it. The
#: national doctrine's rules read it whole; the local loss-family rules read
#: the part that
#: :data:`~microcosm.build.uk_runtime.target_weights.UK_LOCAL_LOSS_FAMILY_SOURCES`
#: names.
UK_LOSS_FAMILIES: Mapping[str, Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "dwp_universal_credit": _UNIVERSAL_CREDIT,
        "hmrc_spi": _SPI_BY_SOURCE,
        "hmrc_spi_scotland_property": _SCOTLAND_PROPERTY,
    }
)


def uk_loss_families(
    families: Sequence[str],
    contract_target_ids: Sequence[str | None],
) -> list[str]:
    """Each row's loss family: its register family, or the one declared.

    A row of a family :data:`UK_LOSS_FAMILIES` names takes the loss family its
    contract target is listed under; a row of such a family whose contract
    target is not listed is refused, never left in a remainder.
    """

    return loss_families(families, contract_target_ids, UK_LOSS_FAMILIES)
