"""The UK FRS spine as a cell-ownership graph.

The packaged source manifest is the single stage roster.  Declaration order
is intentionally irrelevant after construction: every stage conservatively
declares the complete live slice it can observe, and ``compile_graph`` derives
the same chain from those ownership edges.  The legacy driver's second,
hand-maintained ordering is therefore unnecessary.

Declared rewrites use :class:`microcosm.graph.Owned` cells on a population
version with a base.  A keep-all population boundary opens such a version
where needed.  Structural nodes still cannot own cells, so an EXPAND node is
followed by an ordinary claim node for the cells it materialized.
"""

from __future__ import annotations

import hashlib
import json
import operator
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata

from microcosm.graph import (
    ArtifactOutput,
    Graph,
    KernelRegistry,
    Node,
    Owned,
    Slice,
    SourceRef,
    StructuralDelta,
    compile_graph,
)

from ..country_spec import CountrySpec, load_country_spec
from ..stage_evidence import STAGE_EVIDENCE_TYPE
from .atomic_area_conditioning import SUPPORT_CHANNEL_BRANCH, UK_SPINE_AREA_COLUMNS
from .atomic_area_support import CONDITIONED_SOURCES, SYSTEMS
from .household_lineage import UK_COPY_LINEAGE
from .national_sampling import UK_SAMPLE_SEED_DEFAULT

__all__ = [
    "UK_SPINE_ASSEMBLED_FINAL_STAGE",
    "UK_SPINE_STRUCTURAL_STAGES",
    "uk_registry",
    "uk_spine_endpoint",
    "uk_spine_graph",
    "uk_spine_operation_inventory",
]


UK_SPINE_STRUCTURAL_STAGES = frozenset(
    {
        "geographic_expand",
        "spi_support_channel",
        "spi_income_band_donors",
        "high_value_home_support",
        "cgt_support_split",
        "cgt_incidence_clone",
        "cgt_incidence_anchor",
        "cgt_residential_split",
    }
)

#: The last stage of the assembled checkpoint: everything through the base
#: FRS mapping and the stochastic draws, with the HMRC leaves, the annual
#: income spells, the geographic clones, their keys and their areas (the
#: area draw, the local authority and the fuel-relief flag), which run before
#: the draws, and the BRMA, which runs after them, since the engine's
#: LHA_category reads frs_take_up's would_claim_uc (microcosm#931). area_brma
#: took frs_brma's place, and the boundary with it. A name, not an index — a
#: position standing in for a key is correct only while two
#: independently-maintained orderings happen to agree (the uk-data#468 class).
#: The graph freezes the checkpoint after it, and the graph's spine gates and
#: the plan path read it, so an assembled-phase gate's stage is checked
#: against the boundary the build runs (the third and fourth reviews of
#: microcosm#1422).
UK_SPINE_ASSEMBLED_FINAL_STAGE = "area_brma"

# The executor's mass ledger is weighted *person* mass per stratum
# (``Frame.stratum_mass``: household weights broadcast through membership), so
# ``conserve`` is satisfiable only by an expansion that keeps household
# composition fixed.  CGT cloning does (a clone is its source household at
# half weight), and so does the CGT support split (every copy is its source
# household at an equal share of its weight, microcosm#1045).  The SPI
# support channel does not: it stacks synthetic
# households whose person counts differ from the FRS households whose mass
# they take over, so household mass is conserved exactly (the stage's
# ``allocate_zero_weight_prior_mass`` declares ``conservation: exact_total``)
# while person mass moves with the composition change.  On the FRS 2024-25
# spine that is 68.25m -> 65.44m persons, which ``conserve`` rejects at the
# node.  The node therefore *declares* its mass change: the kernel states the
# person-mass ledger the executor verifies and asserts the household-mass
# invariant itself (``UKExpandStageKernel``).
_STRUCTURAL_MASS = {
    # The geographic clones copy every household K ways at an equal share of
    # its weight (microcosm#931), so person mass is conserved, to rounding.
    "geographic_expand": "conserve",
    "spi_support_channel": "declared",
    # The reserved income rows are funded from the incumbent households of
    # each donor's region (microcosm#1063): household mass is conserved
    # exactly, and person mass moves with the composition of the copied
    # households, as it does for the support channel.
    "spi_income_band_donors": "declared",
    # The high-value home support copies whole households at equal weight
    # (microcosm#1240), so person mass is conserved like the CGT support split.
    "high_value_home_support": "conserve",
    "cgt_support_split": "conserve",
    "cgt_incidence_clone": "conserve",
    # The residential split divides each liable household into arms that are
    # identical in composition (microcosm#1063), so person mass is conserved.
    "cgt_residential_split": "conserve",
    "cgt_incidence_anchor": "conserve",
}

_STRUCTURAL_WEIGHT_KIND = {
    # The clones keep the root's design weights: an EXPAND may carry its
    # base's kind (microcosm#931).
    "geographic_expand": "design",
    "spi_support_channel": "importance",
    "spi_income_band_donors": "importance",
    "high_value_home_support": "importance",
    "cgt_support_split": "importance",
    "cgt_incidence_clone": "importance",
    "cgt_residential_split": "importance",
    "cgt_incidence_anchor": "importance",
}

# Open-surface readers (``_STAGE_CONSUMES`` of ``None``) bind every live cell
# of their version, including cells a later stage in the same version rewrites.
# Opening a version before each UC rewrite keeps those earlier readers on the
# incumbent UC cells instead of the later owner, which would otherwise form a
# declaration cycle.  ``uc_reporter_redraw`` follows the WAS, LCFS and ETB
# stages because its engine screen reads the WAS capital proxy for benefit
# units without an observed FRS capital answer.
_READER_ISOLATION_BOUNDARIES = frozenset(
    {
        # The employment shell rewrites the root person cells
        # soc2020_major_group, sic_industry_division and employment_sector after
        # the open-surface SPI income stage and the company cars, which would
        # otherwise bind them (microcosm#1490).
        "spi_employment_shell",
        # The housing shell rewrites root household cells after the
        # open-surface SPI income stage and the company cars, which would
        # otherwise bind them.
        "spi_housing_shell",
        "uc_reporter_redraw",
        # The SPI benefit pass rewrites cells the open-surface readers before
        # it bind: the SPI income stage's reports, frs_disability's flags,
        # frs_education's receives_benefits_in_own_right and frs_take_up's
        # would_claim_uc (microcosm#1095).
        "spi_benefit_coherence",
        "uc_capital_coherence",
        # The Universal Credit redraw rewrites ``would_claim_uc``, which the
        # open-surface readers before it bind (microcosm#1334).
        "uc_take_up",
        # The Pension Credit redraw rewrites ``frs_take_up``'s would_claim_pc,
        # which the open-surface readers before it bind (microcosm#1069).
        "pension_credit_take_up",
        # The Child Benefit redraw rewrites ``frs_take_up``'s two Child Benefit
        # flags (microcosm#1063) and the SPI income stage's Child Benefit
        # reports on the copies (microcosm#1508), which the open-surface
        # readers before it bind.
        "child_benefit_take_up",
        # The Carer's Allowance draw rewrites ``would_claim_carers_allowance``,
        # the root cell the SPI income stage refreshes, which the open-surface
        # readers before it bind (microcosm#1319).
        "carers_allowance_take_up",
        # The copies' childcare re-draw rewrites ``frs_take_up``'s childcare
        # flags and extended-hours usage, which the open-surface readers before
        # it bind.
        "childcare_copy_take_up",
        # ``frs_education_grant_split`` rewrites the root cell
        # ``education_grants`` that the open-surface ``frs_legacy_proxies``
        # reader already bound to.  In the root version that rewrite opened a
        # boundary by the same-version owner rule; now that ``age_tail`` opens
        # its own version right after the root, the root cells are inherited
        # rather than owned there, so the isolation must be declared.
        "frs_education_grant_split",
        # The company cars carve their benefits out of the tape rows' pay, and
        # take their UC gainful self-employment again on it, right after the
        # open-surface SPI income stage, which would otherwise bind the cells
        # they rewrite (PolicyEngine/uk-autumn-budget-dashboard-2026#316).
        "company_cars",
        # The SPI income stage rewrites the root income and report cells right
        # after the open-surface SPI copies' area stage, which would otherwise
        # bind them, while the income stage, itself open, reads the keys and
        # areas that stage rewrites (microcosm#931).
        "hmrc_spi_income_spine",
        # The student-loan stage moves each household's balance to its
        # borrowers, rewriting was_wealth's ``student_loan_balance``, which the
        # open-surface readers before it bind (microcosm#1095 B9).
        "student_loans",
        # G6, the council-tax localisation, rewrites the housing shell's
        # council tax, rebate and person council tax reduction right after
        # private_rent, whose finite reader anchors on the shell's person
        # council tax reduction; without its own version the private rents
        # would bind G6's reduction and G6 the private rents' rent, a cycle
        # (microcosm#931).
        "council_tax_localise",
    }
)
# ``age_tail`` needs no isolation entry: it is declared immediately after the
# root stage, and the root version already owns ``age``, so the same-version
# owner rule opens its boundary.  Every later age reader then binds to the
# disaggregated cell — the #785 contract — instead of the top-coded root.

#: The three conditioned atomic-area supports, by the ids sources.yaml
#: declares them under, in the systems' order: graph sources of their raw
#: bytes, which the area stages decode and hold to canonical bytes
#: (microcosm#931).
_ATOMIC_SUPPORT_SOURCES = tuple(CONDITIONED_SOURCES[system] for system in SYSTEMS)
#: The split sources read as raw bytes; every other is a pinned local table.
_RAW_BYTE_SOURCES = frozenset(_ATOMIC_SUPPORT_SOURCES)

_SPLIT_STAGE_SOURCES: Mapping[str, tuple[str, ...]] = {
    "frs_spine": ("frs",),
    "frs_relationships": ("frs",),
    "frs_employment": ("frs",),
    "frs_council_tax": ("frs",),
    "frs_education": ("frs",),
    "frs_legacy_proxies": ("frs",),
    "was_wealth": ("was",),
    "was_lisa": ("was", "was_person"),
    # The ISA subscriptions split household ISA balances by a WAS donor
    # household's holding pattern (microcosm#1415).
    "isa_subscriptions": ("was", "was_person"),
    # The company cars draw list prices from WAS round-8 company cars
    # (PolicyEngine/uk-autumn-budget-dashboard-2026#316).
    "company_cars": ("was_person",),
    # The finance-cost model trains on the SPI tape (microcosm#1106).
    "property_components": ("spi",),
    "nts_bus_travel": (
        "nts_household",
        "nts_individual",
        "nts_trip",
        "nts_stage",
        "nts_ticket",
    ),
    # The zero-emission share by income fifth and the household-paid road-fuel
    # mix read the NTS private cars (microcosm#1095 B3, J2 and K).
    "lcfs_consumption": (
        "lcfs_household",
        "lcfs_person",
        "nts_household",
        "nts_vehicle",
    ),
    "etb_vat": ("etb",),
    "etb_services": ("etb",),
    "aps_occupation": ("aps",),
    "frs_hmrc_spine_leaves": ("frs",),
    "frs_annual_income_spells": ("frs",),
    "spi_income_band_donors": ("spi",),
    "hmrc_spi_income_spine": ("spi", "hmrc_income"),
    # The area draw, the fuel-relief flag's roster, the SPI copies' own draw,
    # the council-tax localisation's draw cells, the housing shell's
    # reference Band D for SPI copies and the high-value support copies' own
    # draw read the three conditioned atomic-area supports, whose bytes enter
    # their nodes' keys (microcosm#931).
    "atomic_area_assign": _ATOMIC_SUPPORT_SOURCES,
    "rfdr": _ATOMIC_SUPPORT_SOURCES,
    "spi_copy_areas": _ATOMIC_SUPPORT_SOURCES,
    "spi_housing_shell": _ATOMIC_SUPPORT_SOURCES,
    "council_tax_localise": _ATOMIC_SUPPORT_SOURCES,
    "high_value_home_support": _ATOMIC_SUPPORT_SOURCES,
}

_SPLIT_SOURCE_DESCRIPTIONS = {
    "frs": "Pinned local FRS table directory.",
    "was": "Pinned local WAS household donor table.",
    "was_person": "Pinned local WAS person donor table.",
    "nts_household": "Pinned local NTS household donor table.",
    "nts_individual": "Pinned local NTS individual donor table.",
    "nts_trip": "Pinned local NTS trip donor table.",
    "nts_stage": "Pinned local NTS stage donor table.",
    "nts_ticket": "Pinned local NTS ticket donor table.",
    "nts_vehicle": "Pinned local NTS vehicle donor table.",
    "lcfs_household": "Pinned local LCFS household donor table.",
    "lcfs_person": "Pinned local LCFS person donor table.",
    "etb": "Pinned local ETB household donor table.",
    "aps": "Pinned local APS person donor table.",
    "spi": "Pinned local SPI donor table.",
    "hmrc_income": "Pinned local HMRC income facts workbook.",
    **{
        source: (
            f"Registered local {system} conditioned atomic-area support, as raw bytes."
        )
        for system, source in CONDITIONED_SOURCES.items()
    },
}

#: The geographic clones' lineage: each household's true source and its clone.
#: frs_take_up, frs_person_draws and frs_household_draws run on every clone,
#: after geographic_expand, and count their receipts' support before the
#: copies, which the shared reader does on the source column wherever the
#: frame carries it, refusing the clone index without it (microcosm#931).
#: frs_take_up's three anchored draws and frs_person_draws' apprentice walk
#: also read household_clone_index to count their targets within each clone.
_GEOGRAPHIC_CLONE_LINEAGE = frozenset(
    {("household", "source_household_id"), ("household", "household_clone_index")}
)
#: The SPI support channel's branch of the copy lineage: the household columns
#: marking the rows the channel copied, its copies and income band donors,
#: which the council-tax localisation prices at their own draw cell. The
#: later branches are not yet written where it runs (microcosm#931).
_SUPPORT_CHANNEL_LINEAGE = frozenset(
    ("household", column)
    for column in next(
        branch.columns
        for branch in UK_COPY_LINEAGE.branches
        if branch.name == SUPPORT_CHANNEL_BRANCH
    )
)

# ``None`` means the implementation genuinely has an open formula/model
# surface and therefore receives every live cell.  Finite sets are the direct
# Frame reads inventoried from the existing transform.  Structural ids,
# memberships, weights, and strata are executor-carried context rather than
# ordinary owned cells.
_STAGE_CONSUMES: Mapping[str, frozenset[tuple[str, str]] | None] = {
    # The relationship grid is re-read from the pinned adult/child tabs; the
    # frame reads are the disaggregated age (#785 contract) and the HRP flag
    # the derivation must agree with.
    "frs_relationships": frozenset(
        {("person", "age"), ("person", "is_household_head")}
    ),
    "frs_employment": frozenset(),
    "frs_council_tax": frozenset(),
    "frs_disability": frozenset(
        ("person", column)
        for column in (
            "attendance_allowance_reported",
            "dla_sc_reported",
            "dla_m_reported",
            "pip_m_reported",
            "pip_dl_reported",
            "sda_reported",
            "incapacity_benefit_reported",
            "iidb_reported",
            "afcs_reported",
            "esa_contrib_reported",
            "esa_income_reported",
            # The carer link's reads (A3).
            "frs_care_recipients",
            "care_hours",
            "carers_allowance_reported",
            # Its check against DWP's record of the UC carer element (A3 (f)).
            "frs_uc_carer_element",
            "is_claimant_or_partner",
        )
    ),
    "frs_education": frozenset(
        ("person", column)
        for column in (
            "age",
            "universal_credit_reported",
            "jsa_contrib_reported",
            "jsa_income_reported",
            "esa_contrib_reported",
            "esa_income_reported",
        )
    ),
    "frs_legacy_proxies": None,
    "frs_education_grant_split": None,
    "frs_take_up": frozenset(
        ("person", column)
        for column in (
            "child_benefit_reported",
            "pension_credit_reported",
            "universal_credit_reported",
            # The Universal Credit draw's population: units with a UC
            # claimant or partner aged 18 to under Pension Credit qualifying
            # age (#882, microcosm#1095).
            "age",
            "is_uc_claimant",
            # The under-2 usage draw keys on the DfE age, from the age and the
            # months since the last birthday (microcosm#1338).
            "months_since_last_birthday",
        )
    )
    | frozenset({("benunit", "is_married")})
    | _GEOGRAPHIC_CLONE_LINEAGE,
    # is_apprentice draws employees aged 21 to 24 at a rate set by the
    # frame's weights (microcosm#1372), outside full-time education (Vahid's
    # review of microcosm#1535, nit 3), and its receipt reads their pay for
    # the relief the flags imply (microcosm#1373).
    "frs_person_draws": frozenset(
        ("person", column)
        for column in (
            "age",
            "employment_status",
            "is_in_full_time_education",
            "employment_income",
        )
    )
    | _GEOGRAPHIC_CLONE_LINEAGE,
    # One identity-keyed uniform: the stage reads the household id alone.
    "frs_household_draws": frozenset(),
    # The BRMA, in frs_brma's place: one engine materialization of
    # LHA_category over the whole frame, as frs_brma's, so its surface is
    # open (microcosm#931).
    "area_brma": None,
    "was_wealth": None,
    # The LISA model reads the was_wealth household predictors through the
    # engine (household net income over the whole frame), an open surface like
    # the WAS chain it conditions on.
    "was_lisa": None,
    # The factor's mean is taken over FRS-base owners only, so the support
    # channel is a direct read, and over the declared denominator, the WAS
    # chain's draw that its area home values keep (microcosm#931).
    # The factor's mean is over geographic clone 0's FRS-base owners, so the
    # stage reads the clone index (microcosm#931).
    "regional_property_uprating": frozenset(
        {
            ("household", "region"),
            ("household", "main_residence_value"),
            ("household", "main_residence_value_rank_basis"),
            ("household", "property_wealth"),
            ("household", "owned_land"),
            ("household", "other_residential_property_value"),
            # Scaled with its total (microcosm#1521).
            ("household", "buy_to_let_property_value"),
            ("household", "non_residential_property_value"),
            ("household", "household_support_channel"),
            ("household", "household_clone_index"),
        }
    ),
    # Engine-free: the landlords' profit and finance costs, the inputs that
    # split the two income concepts (the income stage's recipient flag, the
    # channel and the household reference person's sub-letting rent), the
    # landlords' ages the FRS-concept finance-cost draw conditions on, and the
    # rental property values the coherence receipt reads (microcosm#1106,
    # microcosm#840). The geographic clone index is declared too, so that a
    # check of the stage can read its frame's clone count (microcosm#931).
    "property_components": frozenset(
        {
            ("person", "age"),
            ("person", "is_household_head"),
            ("person", "person_is_spi_income_recipient"),
            ("person", "person_support_channel"),
            ("person", "property_income"),
            ("person", "property_finance_costs"),
            ("household", "subrent"),
            ("household", "other_residential_property_value"),
            ("household", "non_residential_property_value"),
            ("household", "household_clone_index"),
            # The receipts walk reads each person's clone through the shared
            # clone readers, which count by this column (microcosm#1815).
            ("household", "source_household_id"),
        }
    ),
    # Engine-free: each kind's stock, the region that marks where SDLT
    # applies and the source household the receipt counts distinct support by
    # (uk-data#573, microcosm#1095).
    "property_purchases": frozenset(
        {
            ("household", "region"),
            ("household", "other_residential_property_value"),
            ("household", "non_residential_property_value"),
            ("household", "source_household_id"),
            # Each geographic clone's purchases are fitted on their own
            # (microcosm#1815).
            ("household", "household_clone_index"),
            # The main home's purchase probability reads the owner's home
            # and the reference person's age (microcosm#1521).
            ("household", "tenure_type"),
            ("household", "main_residence_value"),
            ("person", "age"),
            ("person", "is_household_head"),
        }
    ),
    # The NTS band model materializes an engine predictor (household gross
    # income) over the whole frame, an open surface like the LCFS QRF.
    "nts_bus_travel": None,
    "lcfs_consumption": None,
    "etb_vat": None,
    "etb_services": None,
    # The employer pension draw applies an ASHE rate to pay (microcosm#1069).
    "frs_hmrc_spine_leaves": frozenset({("person", "employment_income")}),
    # The annual income descriptors re-read the pinned adult, job and household
    # tabs; the frame reads are the current income columns they qualify and
    # the donor cells' age and sex.
    "frs_annual_income_spells": frozenset(
        ("person", column)
        for column in (
            "employment_income",
            "self_employment_income",
            "age",
            "gender",
        )
    ),
    # The FRS year ager reads every column the FRS stages write, so that it
    # can refuse one its declaration neither ages nor exempts (microcosm#1765).
    "frs_year_aging": None,
    # Scotland's bills are levelled to the Scottish liability once, after the
    # years are aged, at the spine design weights (microcosm#1765).
    "scottish_council_tax_level": frozenset(
        {("household", "council_tax"), ("household", "region")}
    ),
    # The geographic clones copy whole households, so their surface is open
    # (microcosm#931).
    "geographic_expand": None,
    # The geography key reads each household's true source, its source year
    # and its clone, the lineage geographic_expand writes (microcosm#931).
    "geographic_identity": frozenset(
        {
            ("household", "source_household_id"),
            ("household", "source_year"),
            ("household", "household_clone_index"),
        }
    ),
    # Engine-free: the area draw reads each household's geography key, region,
    # IMD decile and observed council-tax band, the root's area-conditioning
    # carriers, and its true source and clone, which its evidence counts by
    # (microcosm#931).
    "atomic_area_assign": frozenset(
        {
            ("household", "geography_household_key"),
            ("household", "region"),
            ("household", "imd_decile"),
            ("household", "council_tax_band"),
            ("household", "council_tax_band_observed"),
        }
    )
    | _GEOGRAPHIC_CLONE_LINEAGE,
    # Engine-free: the local authority reads the drawn district code
    # (microcosm#931).
    "local_authority": frozenset({("household", "local_authority_code")})
    | _GEOGRAPHIC_CLONE_LINEAGE,
    # Engine-free: the fuel-relief flag reads the drawn output area and its
    # system (microcosm#931).
    "rfdr": frozenset(
        {("household", "atomic_area_code"), ("household", "atomic_area_system")}
    )
    | _GEOGRAPHIC_CLONE_LINEAGE,
    "spi_support_channel": None,
    "spi_income_band_donors": None,
    # The SPI copies' areas read every household's copy path and rewrite the
    # copies' keys and areas, and Northern Ireland's copies take one engine
    # materialization of LHA_category over their households: an open surface
    # (microcosm#931).
    "spi_copy_areas": None,
    "hmrc_spi_income_spine": None,
    # Engine-free: the occupation predictors, the drawn-row rule and the channel
    # split. The rewritten occupation, industry and sector cells arrive as the
    # rewrite's incumbents (microcosm#1490). The lineage live here lets the fit
    # fold geographic clones into each survey record, and the receipt count
    # true sources (microcosm#931).
    "spi_employment_shell": frozenset(
        {
            ("person", "age"),
            ("person", "gender"),
            ("person", "employment_status"),
            ("person", "employment_income"),
            ("person", "self_employment_income"),
            ("person", "savings_interest_income"),
            ("person", "dividend_income"),
            ("person", "private_pension_income"),
            ("person", "person_is_spi_income_recipient"),
            ("person", "hmrc_spi_pay"),
            ("household", "region"),
            ("household", "household_support_channel"),
            ("household", "household_support_clone_index"),
            ("household", "source_household_id"),
            ("household", "household_clone_index"),
        }
    ),
    # Engine-free: the sub-major predictors, the major group it nests in, the
    # draw keys and the channel split (microcosm#1490).
    "aps_occupation": frozenset(
        {
            ("person", "age"),
            ("person", "gender"),
            ("person", "employment_status"),
            ("person", "employment_income"),
            ("person", "sic_industry_division"),
            ("person", "soc2020_major_group"),
            ("person", "person_is_spi_income_recipient"),
            ("person", "hmrc_spi_pay"),
            ("person", "person_source_id"),
            ("household", "region"),
            ("household", "household_support_channel"),
            ("household", "source_household_id"),
        }
    ),
    # Engine-free: the housing predictors and the channel split. The rewritten
    # housing and benefit cells arrive as the rewrite's incumbents. The
    # lineage live here lets the model fold geographic clones into each survey
    # household, and names the support channel's copies, whose Great Britain
    # bills the stage prices at their region's expected Band D on the
    # conditioned supports it reads as graph sources. It reads no household
    # area column (microcosm#931).
    "spi_housing_shell": frozenset(
        {
            ("household", "source_household_id"),
            ("household", "household_support_clone_index"),
            ("household", "household_clone_index"),
            ("person", "age"),
            ("person", "is_household_head"),
            ("person", "employment_income"),
            ("person", "self_employment_income"),
            ("person", "private_pension_income"),
            ("person", "savings_interest_income"),
            ("person", "individual_savings_account_interest_income"),
            ("person", "dividend_income"),
            ("person", "property_income"),
            ("person", "other_investment_income"),
            ("person", "state_pension_reported"),
            ("household", "region"),
            ("household", "ons_household_type"),
            ("household", "council_tax_single_adult_raw"),
            ("household", "household_support_channel"),
        }
    ),
    # Engine-free: the private rents read each household's geography key, its
    # region, tenure, bedrooms, BRMA and channel, and its true source and
    # clone, which its rule and evidence count by. The rewritten rent arrives
    # as the rewrite's incumbent (microcosm#931).
    "private_rent": frozenset(
        {
            ("household", "geography_household_key"),
            ("household", "region"),
            ("household", "tenure_type"),
            ("household", "num_bedrooms"),
            ("household", "brma"),
            ("household", "household_support_channel"),
        }
    )
    | _GEOGRAPHIC_CLONE_LINEAGE,
    # Engine-free: the council-tax localisation reads each household's draw
    # inputs (its geography key, region, IMD decile and council-tax band, and
    # whether the band was observed), its drawn area, system and local
    # authority, its bill's provenance and the statute's single-adult flag,
    # the support channel's branch of its copy path, and its true source and
    # clone, which its evidence counts by. The rewritten bill, rebate and
    # person reduction arrive as the rewrite's incumbents (microcosm#931).
    "council_tax_localise": frozenset(
        {
            ("household", "geography_household_key"),
            ("household", "region"),
            ("household", "imd_decile"),
            ("household", "council_tax_band"),
            ("household", "council_tax_band_observed"),
            ("household", "atomic_area_code"),
            ("household", "atomic_area_system"),
            ("household", "local_authority_code"),
            ("household", "council_tax_bill_provenance"),
            ("household", "council_tax_single_adult_raw"),
        }
    )
    | _SUPPORT_CHANNEL_LINEAGE
    | _GEOGRAPHIC_CLONE_LINEAGE,
    # Runs one temporary engine materialization over the whole frame for its
    # award screen, so its input surface is genuinely open.
    "uc_reporter_redraw": None,
    # One engine materialization of the limited capability proxy, the UC
    # claimant role and carer status over the whole frame, beside the admin
    # status carrier (microcosm#1095, Y1): an open surface.
    "uc_limited_capability": None,
    # One engine materialization of the housing costs element over the whole
    # frame, beside the admin status carrier (B1 of microcosm#1710): an open
    # surface.
    "uc_housing_costs_claim": None,
    # One temporary engine materialization of the Universal Credit award over
    # the whole frame, which also hands the stage the source lineage its pools
    # and receipt count by: an open surface (microcosm#1334).
    "uc_take_up": None,
    # One temporary engine materialization of Pension Credit entitlement over
    # the whole frame: an open surface, like the UC award screen.
    "pension_credit_take_up": None,
    # One temporary engine materialization of the free TV licence share and the
    # HBAI income over the whole frame, which also hands the stage the source
    # lineage its receipt counts by: an open surface (microcosm#2040).
    "tv_licence_holding": None,
    # One temporary engine materialization of Child Benefit eligibility and
    # adjusted net income over the whole frame: an open surface.
    "child_benefit_take_up": None,
    # One temporary engine materialization of the Carer's Allowance earnings
    # test over the whole frame: an open surface, which also hands the stage
    # the source lineage its receipt counts by (microcosm#1319).
    "carers_allowance_take_up": None,
    "spi_benefit_coherence": frozenset(
        {
            ("person", "person_support_channel"),
            ("person", "person_source_id"),
            *(
                ("person", column)
                for column in (
                    "jsa_contrib_reported",
                    "jsa_income_reported",
                    "income_support_reported",
                    "working_tax_credit_reported",
                    "child_tax_credit_reported",
                    "sda_reported",
                    "ssmg_reported",
                    "iidb_reported",
                    "afcs_reported",
                    "bsp_reported",
                    "war_widows_pension_reported",
                    "widowed_parents_allowance_reported",
                    "universal_credit_reported",
                    "esa_contrib_reported",
                    "esa_income_reported",
                    "attendance_allowance_reported",
                    "dla_sc_reported",
                    "dla_m_reported",
                    "pip_m_reported",
                    "pip_dl_reported",
                    "incapacity_benefit_reported",
                    "aa_category",
                    "dla_sc_category",
                    "dla_m_category",
                    "pip_m_category",
                    "pip_dl_category",
                    "is_disabled_for_benefits",
                    "is_enhanced_disabled_for_benefits",
                    "receives_benefits_in_own_right",
                    # The UC draw's population (frs_take_up's rule).
                    "is_uc_claimant",
                    # The work tests of the contributory awards: the copy's
                    # earnings and its twin's hours (microcosm#1095 B10).
                    "employment_income",
                    "self_employment_income",
                    "hours_worked",
                    # The pension payments the receipt reads beside them.
                    "private_pension_income",
                )
            ),
            # The receipt counts support by source household.
            ("household", "source_household_id"),
            # The UC draw's residual counts within each geographic clone, as
            # frs_take_up's does; without the index on the stage's surface
            # the draw would count over every clone (microcosm#1815).
            ("household", "household_clone_index"),
            ("benunit", "benunit_support_channel"),
            ("benunit", "would_claim_uc"),
        }
    ),
    "uc_capital_coherence": frozenset(
        {
            # The lineage live here lets the donor pool fold geographic clones
            # into each survey benefit unit (microcosm#931).
            ("household", "source_household_id"),
            ("household", "household_support_channel"),
            ("household", "household_support_clone_index"),
            ("household", "household_clone_index"),
            ("household", "household_is_high_value_support_copy"),
            ("household", "high_value_support_copy_index"),
            ("person", "is_benunit_head"),
            ("person", "is_parent"),
            ("person", "person_support_channel"),
            ("person", "universal_credit_reported"),
            # The capital cells' financial investment income (microcosm#1095).
            ("person", "savings_interest_income"),
            ("person", "individual_savings_account_interest_income"),
            ("person", "dividend_income"),
            ("person", "other_investment_income"),
            # The recorded capitals' property: the household reference
            # person's unit holds it (microcosm#1095).
            ("person", "is_household_head"),
            ("household", "owned_land"),
            ("household", "other_residential_property_value"),
            ("household", "non_residential_property_value"),
            # Netted off the property each is secured on (microcosm#1095).
            ("household", "other_residential_property_secured_debt"),
            ("household", "non_residential_property_secured_debt"),
            ("benunit", "benunit_support_channel"),
            ("benunit", "dependent_children"),
            ("benunit", "frs_benunit_capital"),
            ("benunit", "is_married"),
            ("benunit", "would_claim_uc"),
        }
    ),
    # The Move to UC claim draw reads each unit's legacy and Universal Credit
    # receipts and its would_claim_uc, after their last writers, the claimant
    # and partner whose reports count (pe-uk#2549), and the source household
    # its receipt counts distinct support by (uk-data#534, microcosm#1095).
    "uc_legacy_closure_take_up": frozenset(
        {
            ("person", "is_claimant_or_partner"),
            ("person", "child_tax_credit_reported"),
            ("person", "working_tax_credit_reported"),
            ("person", "housing_benefit_reported"),
            ("person", "esa_income_reported"),
            ("person", "income_support_reported"),
            ("person", "jsa_income_reported"),
            ("person", "universal_credit_reported"),
            ("benunit", "would_claim_uc"),
            ("household", "source_household_id"),
        }
    ),
    "uc_deduction_attributes": frozenset({("household", "region")}),
    # The support splits copy whole households, so their surfaces are open.
    # The high-value split then places its copies, and Northern Ireland's
    # take one engine materialization of LHA_category over their households
    # (microcosm#931).
    "high_value_home_support": None,
    "cgt_support_split": None,
    "cgt_incidence_clone": None,
    # The residential split copies whole households into arms, so its
    # surface is open (microcosm#1063).
    "cgt_residential_split": None,
    # The amounts redraw conditions on age and household region as well as
    # the income proxy (microcosm#725), ranks gainers on household investable
    # wealth (microcosm#1014) and keys its placement receipts on the support
    # split's family count (microcosm#1045); all are context carriers,
    # declared here so the ownership record names them. Its rank-key receipt
    # counts a band's persons in true source households (microcosm#931). The
    # income proxy takes the losses brought forward off the trading profit
    # when the frame carries them (microcosm#1095), so loss relief is read
    # with the proxy's components.
    "hmrc_cgt_gains_spine": _GEOGRAPHIC_CLONE_LINEAGE
    | frozenset(
        {
            ("household", "household_is_cgt_support_copy"),
            ("household", "cgt_support_copies"),
            *(
                ("person", column)
                for column in (
                    "capital_gains",
                    "employment_income",
                    "self_employment_income",
                    "savings_interest_income",
                    "dividend_income",
                    "miscellaneous_income",
                    "private_pension_income",
                    "property_income",
                    "state_pension_reported",
                    "individual_savings_account_interest_income",
                    "loss_relief",
                    "age",
                )
            ),
            ("household", "region"),
            *(
                ("household", column)
                for column in (
                    "gross_financial_wealth",
                    "corporate_wealth",
                    "other_residential_property_value",
                    "non_residential_property_value",
                )
            ),
        }
    ),
    # The asset-type stage classifies the redrawn net gains; the AEA it
    # gates on is a policy parameter, not a frame column (microcosm#725). Its
    # flags and types lean towards gainers who show the stock they imply
    # (microcosm#1014), read from these income and wealth columns.
    "hmrc_cgt_asset_type_spine": frozenset(
        {
            *(
                ("person", column)
                for column in (
                    "capital_gains",
                    "property_income",
                    "reports_rent_from_other_property",
                    "self_employment_income",
                    "dividend_income",
                )
            ),
            *(
                ("household", column)
                for column in (
                    "other_residential_property_value",
                    "corporate_wealth",
                    "stocks_and_shares_isa",
                    "gross_financial_wealth",
                )
            ),
        }
    ),
    # The incidence anchor reads the redrawn gains, the carrier income proxy
    # and the clone/donor flags; it writes no cell and only moves household
    # weight between paired rows (microcosm#970). The proxy takes the losses
    # brought forward off the trading profit (microcosm#1095), so loss relief
    # is read with its components (microcosm#1879).
    "cgt_incidence_anchor": frozenset(
        {
            *(
                ("person", column)
                for column in (
                    "capital_gains",
                    "employment_income",
                    "self_employment_income",
                    "state_pension_reported",
                    "private_pension_income",
                    "property_income",
                    "savings_interest_income",
                    "individual_savings_account_interest_income",
                    "dividend_income",
                    "miscellaneous_income",
                    "loss_relief",
                )
            ),
            ("household", "household_is_capital_gains_clone"),
        }
    ),
    "salary_sacrifice": None,
    # One engine materialization of private-school attendance over the whole
    # frame at its weights: an open surface (microcosm#1095).
    "private_school_attendance": None,
    # Two engine materializations of the company car and car fuel benefits
    # over the whole frame: one the stage carves out of the tape rows' pay, and
    # one on its output to check the carve-out. An open surface
    # (PolicyEngine/uk-autumn-budget-dashboard-2026#316).
    "company_cars": None,
    # Subscribers are cells of age, sex, region and the CGT income proxy; the
    # balance split reads the household ISA totals and the payments the LISA
    # holding (microcosm#1415). The receipts count true source households
    # among geographic clone 0's rows (microcosm#931).
    "isa_subscriptions": _GEOGRAPHIC_CLONE_LINEAGE
    | frozenset(
        {
            *(
                ("person", column)
                for column in (
                    "age",
                    "gender",
                    "has_lifetime_isa",
                    "lifetime_isa_balance",
                    "employment_income",
                    "self_employment_income",
                    "state_pension_reported",
                    "private_pension_income",
                    "property_income",
                    "savings_interest_income",
                    "individual_savings_account_interest_income",
                    "dividend_income",
                    "miscellaneous_income",
                    "loss_relief",
                )
            ),
            ("household", "region"),
            ("household", "cash_isa"),
            ("household", "stocks_and_shares_isa"),
        }
    ),
    # The points are drawn within each person's stored PIP awards, by their
    # age group, and the receipt counts support by source household
    # (microcosm#1095, P1), its records among geographic clone 0's rows
    # (microcosm#931).
    "pip_points": frozenset(
        {
            ("person", "pip_dl_category"),
            ("person", "pip_m_category"),
        }
    )
    | _GEOGRAPHIC_CLONE_LINEAGE,
    # The claim statuses are drawn on each person's final self-employment
    # profit, the full-relief group leaves the SPI rows out, and the receipt
    # counts support by source household (microcosm#1428, microcosm#1439),
    # its counts among geographic clone 0's rows (microcosm#931).
    "trading_allowance_receipts": frozenset(
        {
            ("person", "self_employment_income"),
            ("household", "household_is_spi_synthetic"),
        }
    )
    | _GEOGRAPHIC_CLONE_LINEAGE,
    # One engine materialization of the Universal Credit award and its LCWRA
    # element over the whole frame, beside the claim recency carrier, the
    # claimants' ages and the source lineage its pools and receipt count by:
    # an open surface (microcosm#1095).
    "uc_new_claimant_draw": None,
    # The copies' childcare re-draw reads every household's clone path (the
    # lineage columns of each copy stage) and keeps the native units' cells:
    # an open surface, like the other take-up redraws.
    "childcare_copy_take_up": None,
    "student_loans": frozenset(
        {
            ("person", "age"),
            ("person", "student_loans"),
            ("person", "student_loan_repayments"),
            # Re-split to the borrowers once the plans are set (microcosm#1095
            # B9).
            ("person", "student_loan_balance"),
            ("person", "current_education"),
            ("person", "highest_education"),
            ("person", "reports_outstanding_student_loan"),
            ("person", "age_left_full_time_education"),
            ("household", "region"),
        }
    ),
    # Keyed on the structural person_id before any clone provenance exists;
    # the transform refuses a frame that already carries person_source_id.
    "age_tail": frozenset(
        {
            ("person", "age"),
            ("person", "gender"),
        }
    ),
}

_CONTEXT_CARRIERS = frozenset(
    {
        ("person", "age"),
        ("benunit", "frs_benunit_capital"),
        ("household", "region"),
    }
)


@dataclass(frozen=True)
class _Cell:
    entity: str
    column: str
    dtype: str

    @property
    def coordinate(self) -> tuple[str, str]:
        return self.entity, self.column

    def owned(self, *, rewrite: bool = False) -> Owned:
        return Owned(self.entity, self.column, self.dtype, rewrite=rewrite)


_ROOT_PERSON_STRING = {
    "gender",
    "marital_status",
    "frs_uc_lcw_status",
    "frs_condition_limits_activities",
    "frs_uc_carer_element",
    "frs_uc_housing_element_status",
}
_ROOT_PERSON_BOOL = {
    "is_household_head",
    "esa_includes_support_component",
    "is_benunit_head",
    "is_parent",
    "is_blind",
    "is_uc_claimant",
    "is_claimant_or_partner",
    "is_hbai_dependent_child",
    "uc_is_in_startup_period",
    "uc_is_in_gainful_self_employment",
    "reports_rent_from_other_property",
    "stands_as_sole_owner_or_partner_of_company",
    "is_engaged_in_owned_company_trade",
    "owned_company_is_main_employment",
    "owned_company_carries_on_trade",
    "owned_company_carries_on_property_business",
    "would_claim_carers_allowance",
    "frs_company_car_private_fuel",
}
_ROOT_PERSON_INT = {
    "age",
    # The company car carriers' FRS codes (frs_spine.frs_company_car_carriers).
    "frs_company_car_price_band",
    "frs_company_car_fuel_code",
    # The care recipients bitmask (frs_spine.frs_care_recipients).
    "frs_care_recipients",
}
_ROOT_PERSON_FLOAT: set[str] = set()
_ROOT_BENUNIT_TYPES = {
    "frs_benunit_capital": "float64",
    # The claim recency carrier (frs_spine.FRS_UC_CLAIM_MONTHS_COLUMN).
    "frs_uc_claim_months": "float64",
    "is_married": "bool",
    "dependent_children": "int64",
    "liable_for_share_of_household_rent": "bool",
}
_ROOT_HOUSEHOLD_STRING = {
    "region",
    "tenure_type",
    "accommodation_type",
    "council_tax_band",
}
#: imd_decile and council_tax_band_observed are the root's two area-
#: conditioning carriers (frs_spine.FRS_AREA_CONDITIONING_COLUMNS,
#: microcosm#931): the decile int64, 0 where none is observed, and the flag
#: bool.
_ROOT_HOUSEHOLD_INT = {"num_bedrooms", "council_tax_single_adult_raw", "imd_decile"}
_ROOT_HOUSEHOLD_BOOL = {"council_tax_band_observed"}
_STRUCTURAL_COLUMNS = {
    "person_id",
    "person_benunit_id",
    "person_household_id",
    "benunit_id",
    "household_id",
}


def _root_cells(stage_outputs: Iterable[str]) -> tuple[_Cell, ...]:
    cells: list[_Cell] = []
    for column in stage_outputs:
        if column in _STRUCTURAL_COLUMNS:
            continue
        if column in _ROOT_BENUNIT_TYPES:
            cells.append(_Cell("benunit", column, _ROOT_BENUNIT_TYPES[column]))
        elif column in _ROOT_HOUSEHOLD_STRING:
            cells.append(_Cell("household", column, "string"))
        elif column in _ROOT_HOUSEHOLD_INT:
            cells.append(_Cell("household", column, "int64"))
        elif column in _ROOT_HOUSEHOLD_BOOL:
            cells.append(_Cell("household", column, "bool"))
        elif column in _ROOT_PERSON_STRING:
            cells.append(_Cell("person", column, "string"))
        elif column in _ROOT_PERSON_BOOL:
            cells.append(_Cell("person", column, "bool"))
        elif column in _ROOT_PERSON_INT:
            # frs_spine casts age to int64 after checking the raw codes are
            # integral, and age_tail keeps an integer input integer (its
            # bands are integral), so the legacy runner and this declaration
            # agree without relying on the CREATE-time cast (#845).  Rewrites
            # cannot change their base's dtype.  frs_spine writes the company
            # car codes as int64 too.
            cells.append(_Cell("person", column, "int64"))
        elif column in _ROOT_PERSON_FLOAT:
            cells.append(_Cell("person", column, "float64"))
        elif column.startswith("household_"):
            # No root data column currently takes this spelling; keep an
            # explicit failure if the manifest grows rather than guessing.
            raise ValueError(f"Unknown root household cell {column!r}.")
        elif column in {
            "council_tax_reported",
            "council_tax_rebate",
            "water_and_sewerage_charges",
            "domestic_rates",
            "rent",
            "subrent",
            "mortgage_interest_repayment",
            "mortgage_capital_repayment",
            "structural_insurance_payments",
            "housing_service_charges",
            "external_child_payments",
        }:
            cells.append(_Cell("household", column, "float64"))
        else:
            cells.append(_Cell("person", column, "float64"))
    return tuple(cells)


def _cells(
    entity: str,
    columns: Iterable[str],
    dtype: str = "float64",
) -> tuple[_Cell, ...]:
    return tuple(_Cell(entity, column, dtype) for column in columns)


_STAGE_CELLS: Mapping[str, tuple[_Cell, ...]] = {
    "frs_relationships": (
        _Cell("person", "relationship_to_head", "string"),
        _Cell("person", "ons_family_role", "string"),
        _Cell("person", "ons_family_index", "int64"),
        _Cell("person", "is_looked_after_by_local_authority", "bool"),
        _Cell("person", "child_limit_non_parental_caring_exception", "bool"),
        _Cell("household", "ons_household_type", "string"),
    ),
    "frs_employment": (
        _Cell("person", "employment_status", "string"),
        _Cell("person", "employment_sector", "string"),
        _Cell("person", "sic_industry_division", "int64"),
        _Cell("person", "soc2020_major_group", "string"),
    ),
    # The bill, and its provenance: the branch it took, which the council-tax
    # localisation alone reads (microcosm#931).
    "frs_council_tax": (
        _Cell("household", "council_tax", "float64"),
        _Cell("household", "council_tax_bill_provenance", "string"),
    ),
    "frs_disability": (
        *_cells(
            "person",
            (
                "aa_category",
                "dla_sc_category",
                "dla_m_category",
                "pip_m_category",
                "pip_dl_category",
            ),
            "string",
        ),
        *_cells(
            "person",
            (
                "is_disabled_for_benefits",
                "is_enhanced_disabled_for_benefits",
                "cares_for_severely_disabled_person",
            ),
            "bool",
        ),
    ),
    "frs_education": (
        _Cell("person", "current_education", "string"),
        _Cell("person", "highest_education", "string"),
        _Cell("person", "is_in_non_advanced_education", "bool"),
        _Cell("person", "is_in_approved_training", "bool"),
        _Cell(
            "person",
            "age_started_or_accepted_current_education_or_training",
            "int64",
        ),
        _Cell(
            "person",
            "is_before_universal_credit_qualifying_young_person_terminal_date",
            "bool",
        ),
        _Cell("person", "adult_ema", "float64"),
        _Cell("person", "child_ema", "float64"),
        _Cell("person", "receives_benefits_in_own_right", "bool"),
        _Cell("person", "reports_outstanding_student_loan", "bool"),
        _Cell("person", "age_left_full_time_education", "int64"),
        _Cell("person", "is_in_full_time_education", "bool"),
    ),
    "frs_legacy_proxies": _cells(
        "person",
        (
            "legacy_jobseeker_proxy",
            "esa_health_condition_proxy",
            "esa_support_group_proxy",
        ),
        "bool",
    ),
    "frs_education_grant_split": _cells(
        "person",
        ("disabled_students_allowance_eligible_expenses", "education_grants"),
    ),
    "frs_take_up": (
        *_cells(
            "benunit",
            (
                "would_claim_child_benefit",
                "child_benefit_opts_out",
                "would_claim_pc",
                "would_claim_uc",
                "would_claim_tfc",
                "would_claim_extended_childcare",
                "would_claim_universal_childcare",
                "would_claim_targeted_childcare",
                "would_claim_uc_childcare",
            ),
            "bool",
        ),
        _Cell("benunit", "maximum_extended_childcare_hours_usage", "float64"),
        _Cell("person", "max_free_entitlement_hours_used", "float64"),
    ),
    "frs_person_draws": (
        _Cell("person", "would_claim_marriage_allowance", "bool"),
        _Cell("person", "would_claim_scp", "bool"),
        _Cell("person", "attends_private_school_random_draw", "float64"),
        _Cell("person", "tax_free_childcare_spend_routed_share", "float64"),
        _Cell("person", "is_apprentice", "bool"),
    ),
    "frs_household_draws": (
        # The Warm Home Discount receipt draw the engine reads as a stored
        # input (microcosm#1815).
        _Cell("household", "warm_home_discount_random_draw", "float64"),
    ),
    # The BRMA keeps frs_brma's cell, an object column read as a legacy
    # string (microcosm#931).
    "area_brma": (_Cell("household", "brma", "string"),),
    "was_wealth": (
        *_cells(
            "household",
            (
                "owned_land",
                "property_wealth",
                "corporate_wealth",
                "private_pension_wealth",
                "gross_financial_wealth",
                "net_financial_wealth",
                "main_residence_value",
                # The chain's draw of the main residence, which its area home
                # values keep and the regional uprating divides by
                # (microcosm#931).
                "main_residence_value_rank_basis",
                # The point each owner read its knots at, which a moved
                # high-value support copy reads its home at again
                # (microcosm#1815).
                "main_residence_value_slice_point",
                "other_residential_property_value",
                "non_residential_property_value",
                "savings",
            ),
        ),
        _Cell("household", "num_vehicles", "int64"),
        *_cells("household", ("cash_isa", "stocks_and_shares_isa")),
        *_cells("household", ("mortgage_debt", "consumer_debt")),
        _Cell("person", "student_loan_balance", "float64"),
        # The share split and the secured debts (microcosm#1095), and the
        # buy-to-let part of other residential property (microcosm#1521).
        *_cells(
            "household",
            (
                "directly_held_shares",
                "unit_and_investment_trusts",
                "other_residential_property_secured_debt",
                "non_residential_property_secured_debt",
                "buy_to_let_property_value",
            ),
        ),
    ),
    "was_lisa": (
        _Cell("person", "has_lifetime_isa", "bool"),
        _Cell("person", "lifetime_isa_balance", "float64"),
        _Cell("household", "household_lifetime_isa_balance", "float64"),
    ),
    "nts_bus_travel": (
        _Cell("person", "local_bus_use_band", "int64"),
        *_cells(
            "person",
            ("bus_in_london_trips", "other_local_bus_trips", "local_bus_trips"),
        ),
        _Cell("person", "bus_pass_eligible", "bool"),
        _Cell("person", "local_bus_single_fare_share", "float64"),
        _Cell("household", "household_local_bus_trips", "float64"),
    ),
    "regional_property_uprating": _cells(
        "household",
        (
            "main_residence_value",
            "property_wealth",
            "owned_land",
            "other_residential_property_value",
            "buy_to_let_property_value",
            "non_residential_property_value",
        ),
    ),
    # FRS landlords' profit gains the imputed finance costs; receipts are new
    # (microcosm#1106).
    "property_components": _cells(
        "person",
        ("property_income", "property_finance_costs", "property_rental_income"),
    ),
    # Annual purchases from each kind of property stock (uk-data#573).
    # The main home's two rates and the two flags drawn from them
    # (microcosm#1521).
    "property_purchases": (
        _Cell("household", "additional_residential_property_purchased", "float64"),
        _Cell("household", "main_residence_first_purchase_share", "float64"),
        _Cell("household", "main_residence_purchase_probability", "float64"),
        _Cell(
            "household", "main_residential_property_purchased_is_first_home", "bool"
        ),
        _Cell("household", "non_residential_property_purchased", "float64"),
        _Cell("household", "property_purchased", "bool"),
    ),
    "lcfs_consumption": (
        *_cells(
            "household",
            (
                "food_and_non_alcoholic_beverages_consumption",
                "alcohol_and_tobacco_consumption",
                "clothing_and_footwear_consumption",
                "housing_water_and_electricity_consumption",
                "household_furnishings_consumption",
                "health_consumption",
                "transport_consumption",
                "communication_consumption",
                "recreation_consumption",
                "education_consumption",
                "restaurants_and_hotels_consumption",
                "miscellaneous_consumption",
                "petrol_spending",
                "diesel_spending",
                "bus_fare_spending",
                "domestic_energy_consumption",
                "electricity_consumption",
                "gas_consumption",
                # The heating fuels policyengine-uk 2.149.0 reads (pe-uk#2572).
                "liquid_fuel_consumption",
                "solid_fuel_consumption",
            ),
        ),
        _Cell("household", "has_fuel_consumption", "bool"),
        _Cell("household", "uses_energy_prepayment_meter", "bool"),
        # The licence gate's probability, the carrier tv_licence_holding draws
        # the TV licence inputs from (microcosm#2040).
        _Cell("household", "tv_licence_holding_probability", "float64"),
        # The annual kWh the stored spend is priced from, for the energy
        # dashboards; no policyengine-uk input reads them.
        *_cells("household", ("electricity_kwh", "gas_kwh")),
        # The excise step's policyengine-uk inputs (microcosm#1359).
        *_cells(
            "household",
            (
                "beer_litres",
                "cider_litres",
                "wine_litres",
                "spirits_litres",
                "other_fermented_litres",
                "beer_draught_share",
                "cider_draught_share",
                "cigarettes_per_week",
                "hand_rolling_tobacco_grams_per_week",
                "cigars_grams_per_week",
                "other_tobacco_grams_per_week",
                "remote_gaming_net_losses",
                "pool_betting_net_receipts",
                "bingo_net_receipts",
                "national_lottery_ticket_spending",
                "land_based_casino_net_losses",
                "machine_games_lower_rate_net_takings",
                "machine_games_standard_rate_net_takings",
                "machine_games_higher_rate_net_takings",
                "land_based_fixed_odds_betting_net_losses",
                "remote_uk_horseracing_betting_net_losses",
                "remote_other_betting_net_losses",
                "betting_exchange_commission",
                "horse_and_dog_pool_betting_net_losses",
            ),
        ),
        # The vehicle excise duty inputs of the households' own cars
        # (microcosm#1095 B3); the registration date is an ISO date.
        _Cell("person", "car_fuel_type", "string"),
        _Cell("person", "car_co2_emissions", "float64"),
        _Cell("person", "car_engine_size", "float64"),
        _Cell("person", "car_first_registration_date", "string"),
        _Cell("person", "car_is_ved_exempt", "bool"),
    ),
    "etb_vat": (_Cell("household", "full_rate_vat_expenditure_rate", "float64"),),
    "etb_services": (
        *_cells(
            "household",
            (
                "dfe_education_spending",
                "rail_subsidy_spending",
                "bus_subsidy_spending",
                "rail_usage",
            ),
        ),
        *_cells(
            "person",
            (
                "a_and_e_visits",
                "admitted_patient_visits",
                "outpatient_visits",
                "nhs_a_and_e_spending",
                "nhs_admitted_patient_spending",
                "nhs_outpatient_spending",
            ),
        ),
    ),
    "frs_hmrc_spine_leaves": _cells(
        "person",
        (
            "hmrc_spi_pay",
            "hmrc_spi_unemployment_benefit_income",
            "hmrc_spi_incapacity_benefit_income",
            "ossben_identifiable_subset",
            "srp_regular_code5",
            "employer_pension_contributions",
        ),
    ),
    "frs_annual_income_spells": _cells(
        "person",
        (
            "employment_income_annual_share",
            "employment_income_other_spells",
            "self_employment_income_annual_share",
            "self_employment_income_other_spells",
            "private_pension_income_annual_share",
            "contributory_benefits_annual_share",
        ),
    ),
    # Each table's geographic clone index and each household's source
    # columns (microcosm#931), in the order the transform writes them: the
    # source year and key on the base households, then the shared core's
    # source id and clone index. The graph appends an EXPAND's new cells in
    # this order, so it matches the legacy plan's column order.
    "geographic_expand": (
        _Cell("person", "person_clone_index", "int64"),
        _Cell("benunit", "benunit_clone_index", "int64"),
        _Cell("household", "source_year", "int64"),
        _Cell("household", "source_household_key", "string"),
        _Cell("household", "source_household_id", "int64"),
        _Cell("household", "household_clone_index", "int64"),
    ),
    "geographic_identity": (_Cell("household", "geography_household_key", "string"),),
    # The area draw's three assignment and ten ladder columns, the engine's
    # local authority and the fuel-relief flag (microcosm#931), in the order
    # each stage writes them.
    "atomic_area_assign": _cells("household", UK_SPINE_AREA_COLUMNS, "string"),
    "local_authority": (_Cell("household", "local_authority", "string"),),
    "rfdr": (_Cell("household", "in_rural_fuel_duty_relief_area", "bool"),),
    # The households' source columns are geographic_expand's cells; the
    # channel's copies inherit them (microcosm#931).
    "spi_support_channel": (
        _Cell("person", "person_source_id", "int64"),
        _Cell("person", "person_support_channel", "string"),
        _Cell("person", "person_support_clone_index", "int64"),
        _Cell("benunit", "benunit_source_id", "int64"),
        _Cell("benunit", "benunit_support_channel", "string"),
        _Cell("benunit", "benunit_support_clone_index", "int64"),
        _Cell("household", "household_source_id", "int64"),
        _Cell("household", "household_support_channel", "string"),
        _Cell("household", "household_support_clone_index", "int64"),
        _Cell("household", "household_is_spi_synthetic", "bool"),
    ),
    # The reserved copies rewrite the support channel's lineage cells (they
    # join the synthetic channel at clone index 2) and add their own three.
    "spi_income_band_donors": (
        _Cell("person", "person_source_id", "int64"),
        _Cell("person", "person_support_channel", "string"),
        _Cell("person", "person_support_clone_index", "int64"),
        _Cell("benunit", "benunit_source_id", "int64"),
        _Cell("benunit", "benunit_support_channel", "string"),
        _Cell("benunit", "benunit_support_clone_index", "int64"),
        _Cell("household", "household_source_id", "int64"),
        _Cell("household", "household_support_channel", "string"),
        _Cell("household", "household_support_clone_index", "int64"),
        _Cell("household", "household_is_spi_synthetic", "bool"),
        _Cell("household", "household_is_spi_income_band_donor", "bool"),
        _Cell("household", "spi_income_band_donor_lower_bound", "float64"),
        _Cell("person", "person_is_spi_income_band_carrier", "bool"),
    ),
    # The SPI copies' own keys and areas rewrite the cells the identity and
    # area stages own (microcosm#931).
    "spi_copy_areas": (
        _Cell("household", "geography_household_key", "string"),
        *_cells("household", UK_SPINE_AREA_COLUMNS, "string"),
        _Cell("household", "local_authority", "string"),
        _Cell("household", "brma", "string"),
        _Cell("household", "in_rural_fuel_duty_relief_area", "bool"),
    ),
    "hmrc_spi_income_spine": (),  # populated below from typed groups
    "spi_employment_shell": (
        _Cell("person", "soc2020_major_group", "string"),
        _Cell("person", "sic_industry_division", "int64"),
        _Cell("person", "employment_sector", "string"),
    ),
    "aps_occupation": (_Cell("person", "soc2020_sub_major_group", "string"),),
    "spi_housing_shell": (
        *_cells(
            "household",
            ("tenure_type", "accommodation_type", "council_tax_band"),
            "string",
        ),
        _Cell("household", "num_bedrooms", "int64"),
        *_cells(
            "household",
            (
                "council_tax",
                "council_tax_reported",
                "rent",
                "mortgage_interest_repayment",
                "mortgage_capital_repayment",
                "structural_insurance_payments",
                "housing_service_charges",
                "water_and_sewerage_charges",
                "domestic_rates",
                "subrent",
                "council_tax_rebate",
            ),
        ),
        *_cells("person", ("housing_benefit_reported", "council_tax_benefit_reported")),
    ),
    # Great Britain private renters' rents, read off their BRMA's list
    # (microcosm#931).
    "private_rent": (_Cell("household", "rent", "float64"),),
    # The paid bill kept from before the council-tax localisation, then the
    # bill, the rebate and the person council tax reduction it rewrites at
    # each household's local authority (microcosm#931).
    "council_tax_localise": (
        _Cell("household", "council_tax_frs_bill", "float64"),
        *_cells("household", ("council_tax", "council_tax_rebate")),
        _Cell("person", "council_tax_benefit_reported", "float64"),
    ),
    "uc_reporter_redraw": (_Cell("person", "universal_credit_reported", "float64"),),
    "spi_benefit_coherence": (
        *_cells(
            "person",
            (
                "jsa_income_reported",
                "esa_income_reported",
                "income_support_reported",
                "working_tax_credit_reported",
                "child_tax_credit_reported",
                "sda_reported",
                "ssmg_reported",
                "iidb_reported",
                "afcs_reported",
                "bsp_reported",
                "war_widows_pension_reported",
                "widowed_parents_allowance_reported",
                "jsa_contrib_reported",
                "esa_contrib_reported",
            ),
        ),
        *_cells(
            "person",
            (
                "is_disabled_for_benefits",
                "is_enhanced_disabled_for_benefits",
                "receives_benefits_in_own_right",
            ),
            "bool",
        ),
        _Cell("benunit", "would_claim_uc", "bool"),
    ),
    "uc_capital_coherence": (
        _Cell("benunit", "uc_reported_capital", "float64"),
        _Cell("benunit", "pension_credit_reported_capital", "float64"),
        _Cell("benunit", "frs_benunit_capital", "float64"),
        _Cell("benunit", "would_claim_uc", "bool"),
    ),
    "uc_limited_capability": (
        _Cell("person", "uc_limited_capability_for_WRA", "bool"),
        _Cell("person", "uc_limited_capability_for_work", "bool"),
    ),
    "uc_housing_costs_claim": (
        _Cell("benunit", "would_claim_uc_housing_costs_element", "bool"),
    ),
    "uc_take_up": (_Cell("benunit", "would_claim_uc", "bool"),),
    "uc_legacy_closure_take_up": (
        _Cell("benunit", "would_claim_uc_at_legacy_closure", "bool"),
    ),
    "pension_credit_take_up": (
        _Cell("benunit", "would_claim_pc", "bool"),
        _Cell("benunit", "has_mixed_age_couple_pension_credit_saving", "bool"),
    ),
    # The TV licence inputs, drawn from the LCFS gate after Pension Credit
    # take-up and levelled to the BBC (microcosm#2040).
    "tv_licence_holding": _cells(
        "household",
        ("household_owns_tv", "would_evade_tv_licence_fee"),
        "bool",
    ),
    "child_benefit_take_up": (
        _Cell("benunit", "would_claim_child_benefit", "bool"),
        _Cell("benunit", "child_benefit_opts_out", "bool"),
        _Cell("person", "child_benefit_reported", "float64"),
    ),
    "carers_allowance_take_up": (
        _Cell("person", "would_claim_carers_allowance", "bool"),
    ),
    "uc_deduction_attributes": (
        _Cell("benunit", "uc_deduction_random_draw", "float64"),
        _Cell("benunit", "uc_deduction_type_random_draw", "float64"),
        _Cell("benunit", "uc_latent_deduction_rate", "float64"),
        _Cell("benunit", "uc_deduction_combination", "string"),
    ),
    # The support split writes its lineage cells, then rewrites its copies'
    # keys and areas, the cells the identity and area stages own, their
    # council tax, the cells G6 owns, and the home and property total of a
    # copy whose constituency changed, cells the WAS stage owns
    # (microcosm#1815); every other column of a copy is its source
    # household's (microcosm#1045, microcosm#931).
    "high_value_home_support": (
        _Cell("household", "household_is_high_value_support_copy", "bool"),
        _Cell("household", "high_value_support_copies", "int64"),
        _Cell("household", "high_value_support_copy_index", "int64"),
        _Cell("household", "geography_household_key", "string"),
        *_cells("household", UK_SPINE_AREA_COLUMNS, "string"),
        _Cell("household", "local_authority", "string"),
        _Cell("household", "brma", "string"),
        _Cell("household", "in_rural_fuel_duty_relief_area", "bool"),
        *_cells("household", ("council_tax", "council_tax_rebate")),
        _Cell("person", "council_tax_benefit_reported", "float64"),
        *_cells("household", ("main_residence_value", "property_wealth")),
    ),
    "cgt_support_split": (
        _Cell("household", "household_is_cgt_support_copy", "bool"),
        _Cell("household", "cgt_support_copies", "int64"),
        _Cell("household", "cgt_support_copy_index", "int64"),
    ),
    "cgt_incidence_clone": (
        _Cell("household", "household_is_capital_gains_clone", "bool"),
        _Cell("person", "capital_gains", "float64"),
    ),
    "hmrc_cgt_gains_spine": (_Cell("person", "capital_gains", "float64"),),
    # Weights only: the anchor owns no cell (microcosm#970).
    "cgt_incidence_anchor": (),
    # The residential split writes its lineage cells, the solved probability
    # and the residential gains of each arm (microcosm#1063).
    "cgt_residential_split": (
        _Cell("household", "household_is_cgt_residential_clone", "bool"),
        _Cell("household", "cgt_residential_clone_index", "int64"),
        _Cell("person", "cgt_residential_probability", "float64"),
        _Cell("person", "capital_gains_residential_property", "float64"),
    ),
    "hmrc_cgt_asset_type_spine": (
        _Cell("person", "capital_gains_asset_type", "string"),
        _Cell("person", "capital_gains_badr", "float64"),
    ),
    "salary_sacrifice": _cells(
        "person",
        (
            "pension_contributions_via_salary_sacrifice",
            # Bonuses converted to bonus sacrifice (microcosm#1340).
            "pension_contributions_via_bonus_sacrifice",
            "employee_pension_contributions",
            # Converted records' pay drops by the sacrificed amount (microcosm#1069).
            "employment_income",
            # A converted record's pay before the conversion, zero elsewhere:
            # the carrier that makes the rewrite reversible (microcosm#1063).
            "salary_sacrifice_pre_conversion_pay",
        ),
    ),
    "student_loans": (
        _Cell("person", "student_loan_plan", "string"),
        _Cell("person", "student_loan_balance", "float64"),
    ),
    "private_school_attendance": (_Cell("person", "attends_private_school", "bool"),),
    "isa_subscriptions": _cells(
        "person",
        (
            "cash_isa_balance",
            "stocks_and_shares_isa_balance",
            "cash_isa_subscriptions",
            "stocks_and_shares_isa_subscriptions",
            "lifetime_isa_payments",
        ),
    ),
    "pip_points": (
        _Cell("person", "pip_dl_points", "int64"),
        _Cell("person", "pip_m_points", "int64"),
    ),
    "trading_allowance_receipts": (
        _Cell("person", "trading_allowance_claim_status", "string"),
        _Cell("person", "trading_allowance_full_relief", "bool"),
    ),
    "uc_new_claimant_draw": (
        _Cell("benunit", "uc_new_claimant_health_element_draw", "float64"),
    ),
    "company_cars": (
        _Cell("person", "company_car_list_price", "float64"),
        _Cell("person", "company_car_co2_emissions", "float64"),
        _Cell("person", "company_car_fuel_type", "string"),
        _Cell("person", "company_car_electric_range", "float64"),
        _Cell("person", "company_car_capital_contributions", "float64"),
        _Cell("person", "company_car_private_fuel_provided", "bool"),
        # A tape row's pay gives up the benefits carved out of it, and its UC
        # gainful self-employment follows the carved pay. On a tape row without
        # EPB the benefits move from its PAY into its EPB.
        _Cell("person", "employment_income", "float64"),
        _Cell("person", "uc_is_in_gainful_self_employment", "bool"),
        _Cell("person", "hmrc_spi_pay", "float64"),
        _Cell("person", "hmrc_spi_employment_benefits", "float64"),
    ),
    "childcare_copy_take_up": (
        *_cells(
            "benunit",
            (
                "would_claim_tfc",
                "would_claim_extended_childcare",
                "would_claim_universal_childcare",
                "would_claim_targeted_childcare",
            ),
            "bool",
        ),
        _Cell("benunit", "maximum_extended_childcare_hours_usage", "float64"),
        _Cell("person", "max_free_entitlement_hours_used", "float64"),
    ),
    "age_tail": (_Cell("person", "age", "int64"),),
}

_HMRC_SPI_FLOAT_COLUMNS = (
    "charitable_investment_gifts",
    "gift_aid",
    "other_investment_income",
    "hmrc_spi_employment_benefits",
    "hmrc_spi_employment_expenses",
    "hmrc_spi_other_social_security_income",
    "hmrc_spi_taxable_termination_pay",
    "hmrc_spi_miscellaneous_employment_income",
    "hmrc_spi_other_income",
    "hmrc_spi_state_pension_income",
    # Drawn last of the first-stage outputs, so it lands after them (#1106).
    "property_finance_costs",
    "hmrc_spi_employed_income",
    "hmrc_spi_total_earned_income",
    "hmrc_spi_total_investment_income",
    "hmrc_spi_assessable_income",
    "employment_income",
    "self_employment_income",
    "savings_interest_income",
    "dividend_income",
    "private_pension_income",
    "property_income",
    "employee_pension_contributions",
    "employer_pension_contributions",
    "personal_pension_contributions",
    "pension_contributions_via_salary_sacrifice",
    "individual_savings_account_interest_income",
    "universal_credit_reported",
    "pension_credit_reported",
    "child_benefit_reported",
    "housing_benefit_reported",
    "income_support_reported",
    "working_tax_credit_reported",
    "child_tax_credit_reported",
    "attendance_allowance_reported",
    "state_pension_reported",
    "dla_sc_reported",
    "dla_m_reported",
    "pip_m_reported",
    "pip_dl_reported",
    "sda_reported",
    "carers_allowance_reported",
    "iidb_reported",
    "afcs_reported",
    "bsp_reported",
    "war_widows_pension_reported",
    "widowed_parents_allowance_reported",
    "winter_fuel_allowance_reported",
    "council_tax_benefit_reported",
    "jsa_contrib_reported",
    "jsa_income_reported",
    "esa_contrib_reported",
    "esa_income_reported",
    "trading_loss",
    "loss_relief",
    "ni_class_4_losses_brought_forward",
    "owned_company_income_share",
    "hmrc_spi_pay",
    "hmrc_spi_unemployment_benefit_income",
    "hmrc_spi_incapacity_benefit_income",
    # A drawn row's annual income descriptors follow its drawn incomes.
    "employment_income_annual_share",
    "employment_income_other_spells",
    "self_employment_income_annual_share",
    "self_employment_income_other_spells",
    "private_pension_income_annual_share",
    "contributory_benefits_annual_share",
    # A drawn row's private pension is the tape's, which books annuity and
    # trust payments as other income, so its annuity and trust descriptor is
    # zero (microcosm#1428).
    "annuity_and_trust_income",
)
_HMRC_SPI_HIDDEN_STRING = (
    "aa_category",
    "dla_sc_category",
    "dla_m_category",
    "pip_m_category",
    "pip_dl_category",
)
_HMRC_SPI_HIDDEN_BOOL = (
    "is_disabled_for_benefits",
    "is_enhanced_disabled_for_benefits",
    # #882: the carer take-up flag follows the refilled Carer's Allowance
    # receipt on the SPI-redrawn rows; carers_allowance_take_up later opens it
    # to carers over the earnings limit (microcosm#1319).
    "would_claim_carers_allowance",
    # uk-data#527: the UC start-up period holds on a redrawn row only while it
    # stays self-employed.
    "uc_is_in_startup_period",
    # uk-data#525: a redrawn row's gainful self-employment follows its drawn
    # incomes.
    "uc_is_in_gainful_self_employment",
    # A redrawn row's ESA comes from another FRS donor, so its group returns
    # to the engine's default for an award of one's own (microcosm#1095).
    "esa_includes_support_component",
    # A redrawn row drops its FRS twin's landlord carrier: its property income
    # is an SPI donor's (microcosm#1095).
    "reports_rent_from_other_property",
    # The stage-2 fill draws a redrawn row's owner-manager flags beside its
    # incomes (microcosm#1095).
    "stands_as_sole_owner_or_partner_of_company",
    "is_engaged_in_owned_company_trade",
    "owned_company_is_main_employment",
    "owned_company_carries_on_trade",
    "owned_company_carries_on_property_business",
    # The carer link, taken again on the channel's households from the
    # re-imputed disability benefits (A3, microcosm#1095).
    "cares_for_severely_disabled_person",
    # The rows stage 1 drew, read by property_components (microcosm#840).
    "person_is_spi_income_recipient",
)


def _frs_year_aging_cells() -> tuple[_Cell, ...]:
    """The money cells the FRS year ager rewrites in place (microcosm#1765):
    each table's aged columns, as ``uk/frs_record_aging.json`` declares them,
    every one a float64 cell where its stage writes it."""

    from .frs_aging import UK_FRS_AGING_ENTITIES, uk_frs_aging_columns

    return tuple(
        _Cell(entity, column, "float64")
        for entity in UK_FRS_AGING_ENTITIES
        for column in uk_frs_aging_columns(entity)[0]
    )


_STAGE_CELLS = {
    **_STAGE_CELLS,
    "frs_year_aging": _frs_year_aging_cells(),
    "scottish_council_tax_level": (_Cell("household", "council_tax", "float64"),),
    "hmrc_spi_income_spine": (
        *_cells("person", _HMRC_SPI_FLOAT_COLUMNS),
        *_cells("person", _HMRC_SPI_HIDDEN_STRING, "string"),
        *_cells("person", _HMRC_SPI_HIDDEN_BOOL, "bool"),
    ),
}


def _slices(
    live: Mapping[tuple[str, str], _Cell],
    *,
    exclude: frozenset[tuple[str, str]] = frozenset(),
) -> tuple[Slice, ...]:
    by_entity: dict[str, list[str]] = {}
    for coordinate, cell in live.items():
        if coordinate not in exclude:
            by_entity.setdefault(cell.entity, []).append(cell.column)
    return tuple(
        Slice(entity, tuple(columns))
        for entity, columns in sorted(by_entity.items())
        if columns
    )


def _stage_slices(
    live: Mapping[tuple[str, str], _Cell],
    stage: str,
    *,
    exclude: frozenset[tuple[str, str]] = frozenset(),
    shape_anchor: tuple[str, str] | None = None,
) -> tuple[Slice, ...]:
    consumes = _STAGE_CONSUMES[stage]
    if consumes is None:
        return _slices(live, exclude=exclude)
    requested = consumes | _CONTEXT_CARRIERS
    # Frame column order is covered by uk_frame_content_identity.  Until the
    # frozen graph declaration has a shape-only dependency, one cell from the
    # immediately preceding stage anchors that schema-order dependency.  It is
    # intentionally additional to the transform's value reads above.
    if shape_anchor is not None:
        requested = requested | {shape_anchor}
    requested = requested - exclude
    missing = requested - live.keys()
    if missing:
        raise ValueError(
            f"UK graph stage {stage!r} consumes unavailable cells: {sorted(missing)}."
        )
    selected = {coordinate: live[coordinate] for coordinate in sorted(requested)}
    return _slices(selected)


def _deduplicate(cells: Iterable[_Cell]) -> tuple[_Cell, ...]:
    resolved: dict[tuple[str, str], _Cell] = {}
    for cell in cells:
        incumbent = resolved.get(cell.coordinate)
        if incumbent is not None and incumbent.dtype != cell.dtype:
            raise ValueError(
                f"Conflicting declarations for {cell.entity}.{cell.column}: "
                f"{incumbent.dtype!r} and {cell.dtype!r}."
            )
        resolved[cell.coordinate] = cell
    return tuple(resolved.values())


def _manifest_stages(spec: CountrySpec) -> tuple[object, ...]:
    if spec.sources is None:
        raise ValueError("The UK graph requires a source-stage manifest.")
    selected = tuple(spec.sources.stages)
    if not selected or selected[0].stage != "frs_spine":
        raise ValueError("The UK FRS spine manifest must begin with 'frs_spine'.")
    unknown = [stage.stage for stage in selected[1:] if stage.stage not in _STAGE_CELLS]
    if unknown:
        raise ValueError(f"The UK graph has no typed cell inventory for {unknown}.")
    return selected


def _declared_stage_cells(manifest_stage: object) -> tuple[_Cell, ...]:
    stage_name = manifest_stage.stage
    declared = set((*manifest_stage.outputs, *manifest_stage.rewrites))
    if stage_name == "hmrc_spi_income_spine" and manifest_stage.rewrites:
        # The production transform refreshes disability categories/flags on
        # SPI rows in addition to the packaged declared rewrites.  Synthetic
        # reduced manifests which omit the rewrite surface do not perform it.
        declared.update((*_HMRC_SPI_HIDDEN_STRING, *_HMRC_SPI_HIDDEN_BOOL))
    cells = tuple(cell for cell in _STAGE_CELLS[stage_name] if cell.column in declared)
    unresolved = declared - {cell.column for cell in cells}
    if unresolved:
        raise ValueError(
            f"The UK graph has no typed cells for {stage_name}: {sorted(unresolved)}."
        )
    return _deduplicate(cells)


def _stage_contract_sha256(stage: object, spec: CountrySpec) -> str:
    """Bind a node to its manifest operations, seeds, artifacts, and resources."""

    resource_pins = {
        str(artifact["resource"]): str(spec.resource_hashes[artifact["resource"]])
        for artifact in stage.artifacts
        if "resource" in artifact
    }
    payload = {
        "stage": stage.stage,
        "survey": stage.survey,
        "source": stage.source,
        "grain": stage.grain,
        "artifacts": [dict(artifact) for artifact in stage.artifacts],
        "operations": [
            {"kind": operation.kind, **dict(operation.parameters)}
            for operation in stage.operations
        ],
        "outputs": list(stage.outputs),
        "rewrites": list(stage.rewrites),
        "nonnegative_outputs": list(stage.nonnegative_outputs),
        "resource_pins": resource_pins,
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


#: The stages that read raw FRS tabs, each once per pooled FRS year
#: (microcosm#1765), and the three that read each row's year off its ids.
UK_FRS_RAW_TAB_STAGES = frozenset(
    stage for stage, sources in _SPLIT_STAGE_SOURCES.items() if "frs" in sources
)
UK_FRS_YEAR_STAGES = UK_FRS_RAW_TAB_STAGES | {
    "frs_year_aging",
    "geographic_expand",
    "geographic_identity",
}


def uk_frs_year_source(vintage: str, *, anchor: str) -> str:
    """The graph source of one pooled FRS vintage's raw tab directory: the
    anchor's is ``frs``, as before pooling; another's is ``frs_<vintage>``."""

    return "frs" if vintage == anchor else f"frs_{vintage}"


def _older_frs_sources(frs_years: Sequence[str], anchor: str) -> tuple[str, ...]:
    return tuple(
        uk_frs_year_source(vintage, anchor=anchor)
        for vintage in frs_years
        if vintage != anchor
    )


def _source_names(
    stage_name: str,
    source_mode: str,
    *,
    older_frs: tuple[str, ...] = (),
) -> tuple[str, ...]:
    if source_mode == "bundle":
        return ("frs",)
    names = _SPLIT_STAGE_SOURCES.get(stage_name, ())
    if stage_name in UK_FRS_RAW_TAB_STAGES:
        names = (*names, *older_frs)
    return names


def _source_refs(
    source_mode: str, *, older_frs: tuple[str, ...] = ()
) -> tuple[SourceRef, ...]:
    if source_mode == "bundle":
        return (
            SourceRef(
                "frs",
                "csv-tables",
                "Content-bound UK FRS and donor fixture/source bundle.",
            ),
        )
    # The conditioned supports are one file each, read as raw bytes
    # (microcosm#931); every other split source is a table directory or file.
    # A pooled build adds one table directory per older FRS year
    # (microcosm#1765).
    return (
        *(
            SourceRef(
                name,
                "raw-bytes-v1" if name in _RAW_BYTE_SOURCES else "csv-tables",
                description,
            )
            for name, description in _SPLIT_SOURCE_DESCRIPTIONS.items()
        ),
        *(
            SourceRef(
                name, "csv-tables", "Pinned local FRS table directory of a pooled year."
            )
            for name in older_frs
        ),
    )


def _numerical_dependency_versions() -> tuple[tuple[str, str], ...]:
    """Bind installed behavior-bearing libraries, including optional engines.

    The missing marker permits source-only declarations without engine extras;
    installing the engine then produces a different identity, never a false hit.
    microcosm-build does not declare microdf-python, which policyengine-uk
    installs, but private_school_attendance stores its own restatement of the
    engine's percentile rank, by microdf's weighted percentile rank, wherever
    the engine computes the frame clone by clone, so its version is bound too
    (microcosm#931; it is declared at the next lock bump).
    """
    versions = []
    for name in (
        "policyengine-uk",
        "policyengine-core",
        "numpy",
        "pandas",
        "scikit-learn",
        "quantile-forest",
        "microdf-python",
    ):
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            version = "not-installed"
        versions.append((name, version))
    return tuple(versions)


def uk_spine_graph(
    spec: CountrySpec | None = None,
    *,
    source_mode: str = "bundle",
    sample_fraction: float = 1.0,
    sample_seed: int = UK_SAMPLE_SEED_DEFAULT,
    geographic_clones: int = 1,
    frs_years: Sequence[str] | None = None,
) -> Graph:
    """Return the source-bound graph for the packaged UK FRS spine.

    ``geographic_clones`` is the spine's clone count ``K``, 1 to the
    ``geographic_support`` copy-id field's bound. The geographic_expand node
    carries it as a parameter, so it enters that node's key, and through the
    chain every later node's, but never a stage contract (microcosm#931).

    ``frs_years`` are the pooled FRS vintages (microcosm#1765), the anchor
    alone by default. The root, every stage that reads raw FRS tabs and the
    two that read each household's year off its ids carry them as a
    parameter, as the expansion carries K; in split mode each older year is a
    source of its own (:func:`uk_frs_year_source`).
    """

    from .frs_pool import uk_frs_pool
    from .frs_spine import UKFRSSpineStageTransform
    from .geographic_expand import (
        GEOGRAPHIC_CLONE_LIMIT,
        GEOGRAPHIC_EXPAND_STAGE_NAME,
    )

    if source_mode not in {"bundle", "split"}:
        raise ValueError("UK graph source_mode must be 'bundle' or 'split'.")
    if not 0.0 < sample_fraction <= 1.0:
        raise ValueError("UK graph sample_fraction must be in (0, 1].")
    if sample_seed < 0:
        raise ValueError("UK graph sample_seed must be non-negative.")
    try:
        clones = (
            None
            if isinstance(geographic_clones, bool)
            else operator.index(geographic_clones)
        )
    except TypeError:
        clones = None
    if clones is None or not 1 <= clones <= GEOGRAPHIC_CLONE_LIMIT:
        raise ValueError(
            "UK graph geographic_clones must be a whole number from 1 to "
            f"{GEOGRAPHIC_CLONE_LIMIT}, the geographic_support copy-id field's "
            "bound."
        )
    pool = uk_frs_pool(frs_years)
    years = tuple(pool.vintages)
    older_frs = _older_frs_sources(pool.vintages, pool.anchor)
    resolved = load_country_spec("uk") if spec is None else spec
    stages = _manifest_stages(resolved)
    if clones != 1 and not any(
        stage.stage == GEOGRAPHIC_EXPAND_STAGE_NAME for stage in stages
    ):
        raise ValueError(
            "UK graph geographic_clones above 1 needs the "
            f"{GEOGRAPHIC_EXPAND_STAGE_NAME!r} stage, which makes the clones."
        )
    dependency_versions = _numerical_dependency_versions()
    # The root transform loads the complete national-frame seed schema even
    # when a reduced hermetic manifest names only the output under test.
    # CREATE must declare every loaded cell, never merely the StagePlan's
    # historically incomplete ownership surface.
    root_cells = _root_cells(UKFRSSpineStageTransform.output_columns())
    live: dict[tuple[str, str], _Cell] = {cell.coordinate: cell for cell in root_cells}

    nodes: list[Node] = [
        Node(
            id="create_uk_frs",
            kernel="uk.create@1",
            outputs=tuple(cell.owned() for cell in root_cells),
            structural=StructuralDelta.CREATE,
            artifact_outputs=(ArtifactOutput("stage_evidence", STAGE_EVIDENCE_TYPE),),
            sources=_source_names("frs_spine", source_mode, older_frs=older_frs),
            params={
                "time_period": "2024",
                "frs_years": years,
                "stage_contract_sha256": _stage_contract_sha256(stages[0], resolved),
                "sample_fraction": float(sample_fraction),
                "sample_seed": int(sample_seed),
                "numerical_dependencies": dependency_versions,
            },
            description="Load the source-bound UK FRS root population.",
        )
    ]
    current_population = "create_uk_frs"

    # CREATE owns the loaded cells.  The named root stage claims them after a
    # population boundary, keeping the stage roster visible without executing
    # the FRS assembly twice.
    root_boundary = "frs_spine.boundary"
    nodes.append(
        Node(
            id=root_boundary,
            kernel="uk.identity@1",
            inputs=_slices(live),
            structural=StructuralDelta.FILTER,
            base=current_population,
            description="Ownership boundary for the source-assembling root stage.",
        )
    )
    nodes.append(
        Node(
            id="frs_spine",
            kernel="uk.claim@1",
            outputs=tuple(cell.owned(rewrite=True) for cell in root_cells),
            population=root_boundary,
            description="Claim the cells assembled by the UK FRS root transform.",
        )
    )
    current_population = root_boundary
    version_owned = set(live)
    shape_anchor = root_cells[-1].coordinate

    for manifest_stage in stages[1:]:
        stage_name = manifest_stage.stage
        cells = _declared_stage_cells(manifest_stage)
        coordinates = frozenset(cell.coordinate for cell in cells)
        incumbent = frozenset(coordinates & live.keys())

        if stage_name in UK_SPINE_STRUCTURAL_STAGES:
            nodes.append(
                Node(
                    id=stage_name,
                    kernel=f"uk.stage.expand.{stage_name}@1",
                    inputs=_stage_slices(
                        live,
                        stage_name,
                        shape_anchor=shape_anchor,
                    ),
                    params={
                        "stage": stage_name,
                        "numerical_dependencies": dependency_versions,
                        "time_period": "2024",
                        "expand_cells": tuple(
                            (cell.entity, cell.column, cell.dtype) for cell in cells
                        ),
                        "expand_weight_entity": "household",
                        "expand_weight_kind": _STRUCTURAL_WEIGHT_KIND[stage_name],
                        "stage_contract_sha256": _stage_contract_sha256(
                            manifest_stage, resolved
                        ),
                        # The clone count K is the node's, never its stage
                        # contract's (microcosm#931).
                        **(
                            {"geographic_clones": clones}
                            if stage_name == GEOGRAPHIC_EXPAND_STAGE_NAME
                            else {}
                        ),
                        # So are the pooled FRS years (microcosm#1765).
                        **(
                            {"frs_years": years}
                            if stage_name in UK_FRS_YEAR_STAGES
                            else {}
                        ),
                    },
                    structural=StructuralDelta.EXPAND,
                    artifact_outputs=(
                        ArtifactOutput("stage_evidence", STAGE_EVIDENCE_TYPE),
                    ),
                    base=current_population,
                    sources=_source_names(stage_name, source_mode, older_frs=older_frs),
                    mass=_STRUCTURAL_MASS[stage_name],
                    description=f"Run structural UK stage {stage_name}.",
                )
            )
            # A weights-only structural stage (the #970 incidence anchor)
            # materializes no cell, so it has nothing to claim.
            if cells:
                nodes.append(
                    Node(
                        id=f"{stage_name}.owned",
                        kernel="uk.claim@1",
                        outputs=tuple(
                            cell.owned(rewrite=cell.coordinate in incumbent)
                            for cell in cells
                        ),
                        population=stage_name,
                        params={
                            # Amendment 8 projects declared rewrites directly.
                            # These are only the new cells installed physically by
                            # the preceding EXPAND node; structural declarations
                            # still cannot own them (the one remaining interface
                            # gap from lane F).
                            "materialized_expand_outputs": tuple(
                                f"{cell.entity}.{cell.column}"
                                for cell in cells
                                if cell.coordinate not in incumbent
                            )
                        },
                        description=f"Own the cells materialized by {stage_name}.",
                    )
                )
            current_population = stage_name
            version_owned = set(coordinates)
        else:
            # A rewrite needs a version with a base, but it needs a fresh
            # boundary only when this same version already has an owner for
            # that coordinate.  Structural versions already provide a base;
            # do not retain identity FILTERs that existed only to transport
            # lane F's params-carried incumbents.
            if (
                coordinates & version_owned
                or stage_name in _READER_ISOLATION_BOUNDARIES
            ):
                boundary = f"{stage_name}.boundary"
                nodes.append(
                    Node(
                        id=boundary,
                        kernel="uk.identity@1",
                        inputs=_slices(live),
                        structural=StructuralDelta.FILTER,
                        base=current_population,
                        description=f"Ownership boundary before {stage_name} rewrites.",
                    )
                )
                current_population = boundary
                version_owned = set()
            nodes.append(
                Node(
                    id=stage_name,
                    kernel=f"uk.stage.{stage_name}@1",
                    inputs=_stage_slices(
                        live,
                        stage_name,
                        exclude=coordinates,
                        shape_anchor=shape_anchor,
                    ),
                    outputs=tuple(
                        cell.owned(rewrite=cell.coordinate in incumbent)
                        for cell in cells
                    ),
                    population=current_population,
                    artifact_outputs=(
                        ArtifactOutput("stage_evidence", STAGE_EVIDENCE_TYPE),
                    ),
                    params={
                        "stage": stage_name,
                        "numerical_dependencies": dependency_versions,
                        "time_period": "2024",
                        "stage_contract_sha256": _stage_contract_sha256(
                            manifest_stage, resolved
                        ),
                        **(
                            {"frs_years": years}
                            if stage_name in UK_FRS_YEAR_STAGES
                            else {}
                        ),
                    },
                    sources=_source_names(stage_name, source_mode, older_frs=older_frs),
                    description=f"Run UK spine stage {stage_name}.",
                )
            )
            version_owned.update(coordinates)

        for cell in cells:
            live[cell.coordinate] = cell
        if cells:
            shape_anchor = cells[-1].coordinate

        if stage_name == UK_SPINE_ASSEMBLED_FINAL_STAGE:
            checkpoint = f"{UK_SPINE_ASSEMBLED_FINAL_STAGE}.checkpoint"
            nodes.append(
                Node(
                    id=checkpoint,
                    kernel="uk.identity@1",
                    inputs=_slices(live),
                    structural=StructuralDelta.FILTER,
                    base=current_population,
                    description="Freeze the assembled-spine gate population.",
                )
            )
            current_population = checkpoint
            version_owned = set()

    return Graph(
        country="uk",
        sources=_source_refs(source_mode, older_frs=older_frs),
        nodes=tuple(nodes),
    )


def uk_registry(
    implementations: Mapping[str, object] | None = None,
    *,
    graph: Graph | None = None,
    release_stage_results: bool = False,
) -> KernelRegistry:
    """Return kernels for ``graph``, optionally bound to real stage transforms.

    ``release_stage_results`` has each stage drop its retained result once
    its evidence is captured; the default keeps it.
    """

    from .graph_kernels import build_uk_registry

    return build_uk_registry(
        uk_spine_graph() if graph is None else graph,
        {} if implementations is None else implementations,
        release_stage_results=release_stage_results,
    )


@dataclass(frozen=True)
class UKSpineEndpoint:
    """The final population and complete declared cell surface for composition."""

    population: str
    inputs: tuple[Slice, ...]
    stage_names: tuple[str, ...]


def uk_spine_endpoint(graph: Graph) -> UKSpineEndpoint:
    stages = (
        "frs_spine",
        *(str(node.params["stage"]) for node in graph.nodes if "stage" in node.params),
    )
    live = {}
    for node in graph.nodes:
        for owned in node.outputs:
            live[(owned.entity, owned.column)] = _Cell(
                owned.entity, owned.column, owned.dtype
            )
    return UKSpineEndpoint(
        population=compile_graph(graph).versions[stages[-1]],
        inputs=_slices(live),
        stage_names=stages,
    )


def uk_spine_operation_inventory(
    graph: Graph, spec: CountrySpec | None = None
) -> tuple[dict[str, object], ...]:
    """Generate truthful operation ownership from the executable stage roster.

    Conditional fits/draw chains remain one coupled execution unit. In
    particular WAS encoding observes donors and recipients jointly; its fit
    is not advertised as an independently reusable donor-only artifact.
    """
    resolved = load_country_spec("uk") if spec is None else spec
    nodes = {node.id: node for node in graph.nodes}
    rows = []
    for stage in _manifest_stages(resolved):
        node_id = "create_uk_frs" if stage.stage == "frs_spine" else stage.stage
        node = nodes[node_id]
        rows.append(
            {
                "stage": stage.stage,
                "node": node_id,
                "kernel": node.kernel,
                "operations": [
                    {"kind": operation.kind, "parameters": dict(operation.parameters)}
                    for operation in stage.operations
                ],
                "execution_unit": "composite"
                if len(stage.operations) > 1
                else "single",
                "source_inputs": list(node.sources),
                "artifact_outputs": [output.name for output in node.artifact_outputs],
                "randomness": "Existing literal/child seeds and draw order are preserved inside the registered transform.",
                "coupling": (
                    "Donor and recipient region and tenure encoding, twelve segmented fit/draw chains with their child seeds, the tenure and holder strata and the totals derived from drawn components remain coupled."
                    if stage.stage == "was_wealth"
                    else "Source assembly, declared household sample selection and same-kind mass normalization execute once in CREATE."
                    if stage.stage == "frs_spine"
                    else "Declared preparation, fit and application operations execute once in this stage; intermediate models are not independently cached."
                    if any("qrf" in operation.kind for operation in stage.operations)
                    else None
                ),
            }
        )
    return tuple(rows)
