"""Council tax by authority, checked against published totals (microcosm#1521).

Workstream 3 of microcosm#1521 benchmarks each household's council tax, priced
at its own band and its assigned authority's Band D (``council_tax_localise``,
microcosm#931), against each authority's published totals, which
PolicyEngine/chronicle#415 registered:

- England: MHCLG's collection rates release, Table 6a, the net collectable
  debit (QRC4 line 1) of each of the 296 billing authorities, for 2024-25 and
  2025-26. Table 9a restates the same line for 2025-26 and Chronicle does not
  port it again, so England's totals come from Table 6a.
- Wales: the Welsh Government's collection rates, Table 2, each billing
  authority's net collectable debit, which publisher note 3 states net of the
  council tax reduction scheme.
- Scotland: SLGFS 2024-25, Table 2.8, each council's council tax income after
  council tax reduction (CTR), and Table 2.11, each council's reduction in
  liability.

**Like for like.** Every published measure carries one basis
(:data:`UK_COUNCIL_TAX_PUBLISHED_MEASURES`): the bill before reduction, the
bill after reduction, or the reduction itself. A household's three modelled
amounts on the same bases are its bill before reduction, its bill after
reduction, and their difference. A comparison pairs a nation's published
measure with the modelled amount on its basis and nothing else, so a gross
bill is never set against a net total. A nation and basis with no published
measure is listed as not compared. England's net collectable debit is read as
net of council tax support, as ``local_validation_levels.json``'s
``england_council_tax_net`` row reads it.

Scotland's Table 2.8 records income received during the year. It can include
earlier bills and omit current bills still unpaid, so collection timing can
shift the comparison in either direction. In all three nations, published
totals can include charges and premiums on second and empty homes with no
resident household to carry them in the model (D8). So, given each nation's
own dwelling counts (:data:`UK_COUNCIL_TAX_DWELLING_MEASURES`), every
authority row carries beside its ratio the share of its chargeable dwellings
that are second homes or empty homes: England's Council Taxbase, the Welsh
council tax dwellings returns (CT1), and Scotland's chargeable dwellings and
second homes and empty properties tables. Each nation counts empty homes its
own way, so the shares compare within a nation.

**Years.** The check takes the bills' fiscal year and compares each measure
on its published rows for that year. A measure published only for other
years is not compared (:data:`PUBLISHED_YEAR_DIFFERS`) unless the caller
passes a :class:`YearCarry`, a factor for the whole nation or for each
authority, with its reason. The published year and the carry then go
beside that measure's rows. :func:`uk_council_tax_year_carries` builds
each carry from each authority's Band D times its tax base in the two
years (:data:`UK_COUNCIL_TAX_CARRY_BASES`). The dwelling counts and the
tax bases are the ones each nation's councils set that year's tax on
(:data:`UK_COUNCIL_TAX_DWELLING_PERIODS`).

**Per authority.** For each compared nation and basis the check reports every
authority that has household rows or a published total: the modelled total
(the weighted sum of its households' amounts), the published total, their
ratio, the fold gap ``max(ratio, 1 / ratio) - 1`` (how far apart the two
are, the same either way) and a status:

- ``within``, ``review`` or ``flagged``, by the fold gap against the two
  thresholds of :class:`CollectionCheckThresholds`. The plan leaves the
  thresholds open, so the defaults are provisional and the report says so.
  A larger threshold never flags more authorities.
- ``published_only``: a published total and no household row. The check
  lists the authority rather than reading its modelled total as zero.
- ``modelled_only``: household rows and no published total.
- ``published_zero``: a published total of zero, against which no ratio can
  be read.

**Code changes.** Published tables and build rosters date their authority
codes differently: Chronicle's Table 6a package prints Barnsley and Sheffield
under E08000016 and E08000019, the April 2023 roster's codes, while its Table
9a package prints E08000038 and E08000039, the codes ONS gave them in 2025.
``code_changes`` maps a code to the code it is compared under, on both
sides. Each local authority row lists the codes it merges.

**Nations.** A nation's totals are computed from its household rows and its
published rows directly, so they equal the sums of its authorities' totals
only when no row is lost on the way. Northern Ireland levies domestic rates,
not council tax: its rows are left out and the report says so.

**Disclosure.** The authority and nation tables stay in the run directory.
So does the summary (:data:`SUMMARY_SCOPE`), until workstream 10's
disclosure pass (:data:`SUMMARY_RELEASE_CHECK`) has checked every table the
run publishes together. With ``household_id`` and ``source_household_id``, the
check counts distinct sources with positive weight using
:func:`~microcosm.build.uk_runtime.receipt_counts.distinct_carriers`.
The summary lists authorities supported by one or two sources only under
``below_floor``. Their statuses contribute to neither counts nor gate decisions.
The summary withholds a nation's modelled total if the nation or its unmatched
remainder falls below the floor, and the matched ratio if the matched group
does. Without a source count the gate omits authority codes and withholds the
matched ratio.

:func:`load_published_council_tax_totals` reads the published totals from a
local file: a vendored Chronicle facts resource (checked against the
committed feed pin), a consumer-facts JSON-lines file, or a CSV of the table
this check reads. It fetches nothing, and refuses a file that holds no row of
a registered measure. :func:`published_totals_from_rows` turns the rows
:func:`~microcosm.build.uk_runtime.ledger_fact_vendoring.vendored_rows`
returns into the same table. :func:`load_council_tax_dwelling_counts` and
:func:`dwelling_counts_from_rows` read the dwelling counts the same ways,
and :func:`load_council_tax_carry_facts` and :func:`carry_facts_from_rows`
the Band D and tax base facts the carries read.
:func:`council_tax_collection_gate` reads the summary as a report-only gate,
and fails when nothing was compared.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.uk_runtime.chronicle_feed import UKChronicleFeed
from microcosm.build.uk_runtime.ledger_fact_vendoring import (
    VENDORED_RESOURCE_KIND,
    vendor_row,
    verify_vendored_resource_feed_identity,
)
from microcosm.build.uk_runtime.receipt_counts import (
    SOURCE_HOUSEHOLD_COLUMN,
    UK_DISCLOSURE_FLOOR,
    UK_WITHHELD,
    distinct_carriers,
    distinct_count,
    source_household_ids,
)
from microcosm.frame import copy_for_pandas_writes, fragmentation_warnings_silenced

__all__ = [
    "AFTER_REDUCTION",
    "BEFORE_REDUCTION",
    "CARRY_FACTS_COLUMNS",
    "CHARGEABLE",
    "COUNCIL_TAX_AFTER_REDUCTION_COLUMN",
    "DWELLING_COUNTS_COLUMNS",
    "EMPTY_HOMES",
    "ENGLAND",
    "FLAGGED",
    "MODELLED_ONLY",
    "NORTHERN_IRELAND",
    "NO_PUBLISHED_MEASURE",
    "NO_PUBLISHED_ROWS_FOR_YEAR",
    "PROVISIONAL_FLAG_GAP",
    "PROVISIONAL_MAXIMUM_FLAGGED_SHARE",
    "PROVISIONAL_REVIEW_GAP",
    "PUBLISHED_ONLY",
    "PUBLISHED_TOTALS_COLUMNS",
    "PUBLISHED_YEAR_DIFFERS",
    "PUBLISHED_ZERO",
    "REDUCTION",
    "REVIEW",
    "SCOTLAND",
    "SECOND_HOMES",
    "SUMMARY_RELEASE_CHECK",
    "SUMMARY_SCOPE",
    "UK_BILLING_AUTHORITY_PREFIXES",
    "UK_COUNCIL_TAX_BASES",
    "UK_COUNCIL_TAX_CARRY_BASES",
    "UK_COUNCIL_TAX_CODE_CHANGES",
    "UK_COUNCIL_TAX_COLLECTION_CHECK",
    "UK_COUNCIL_TAX_COLLECTION_METHOD",
    "UK_COUNCIL_TAX_COLLECTION_STATUSES",
    "UK_COUNCIL_TAX_DWELLING_MEASURES",
    "UK_COUNCIL_TAX_DWELLING_PERIODS",
    "UK_COUNCIL_TAX_DWELLING_ROLES",
    "UK_COUNCIL_TAX_NATIONS",
    "UK_COUNCIL_TAX_PUBLISHED_MEASURES",
    "WALES",
    "WITHIN",
    "CarryBasis",
    "CollectionCheckThresholds",
    "CouncilTaxCollectionCheck",
    "DwellingCountMeasure",
    "DwellingCountPeriod",
    "PublishedCouncilTaxMeasure",
    "YearCarry",
    "carry_facts_from_rows",
    "carry_facts_table",
    "collection_status",
    "council_tax_collection_gate",
    "dwelling_counts_from_rows",
    "dwelling_counts_table",
    "fold_gap",
    "load_council_tax_carry_facts",
    "load_council_tax_dwelling_counts",
    "load_published_council_tax_totals",
    "published_totals_from_rows",
    "published_totals_table",
    "uk_council_tax_collection_check",
    "uk_council_tax_year_carries",
    "with_council_tax_after_reduction",
]

UK_COUNCIL_TAX_COLLECTION_CHECK = "uk_council_tax_collection"
UK_COUNCIL_TAX_COLLECTION_METHOD = "uk-council-tax-collection-check-v2"

#: The three bases a published total and a modelled amount can share.
BEFORE_REDUCTION = "before_reduction"
AFTER_REDUCTION = "after_reduction"
REDUCTION = "reduction"
UK_COUNCIL_TAX_BASES: tuple[str, ...] = (BEFORE_REDUCTION, AFTER_REDUCTION, REDUCTION)

ENGLAND = "England"
WALES = "Wales"
SCOTLAND = "Scotland"
NORTHERN_IRELAND = "Northern Ireland"
#: The nations that levy council tax, in report order.
UK_COUNCIL_TAX_NATIONS: tuple[str, ...] = (ENGLAND, WALES, SCOTLAND)
#: A GSS code's first letter names its nation.
_NATION_BY_LETTER: Mapping[str, str] = MappingProxyType(
    {"E": ENGLAND, "W": WALES, "S": SCOTLAND, "N": NORTHERN_IRELAND}
)
_GSS_CODE = re.compile(r"^[ENSW]\d{8}$")
#: The GSS entity codes of Great Britain's council tax billing authorities:
#: English unitary authorities, non-metropolitan districts, metropolitan
#: districts and London boroughs, Welsh principal areas and Scottish council
#: areas. A country, region or county code is not an authority here.
UK_BILLING_AUTHORITY_PREFIXES: tuple[str, ...] = (
    "E06",
    "E07",
    "E08",
    "E09",
    "W06",
    "S12",
)


@dataclass(frozen=True)
class PublishedCouncilTaxMeasure:
    """One published per-authority total and the modelled basis it matches.

    ``concept`` is the Chronicle source concept the loader selects and the
    published table's ``measure``; ``source`` names the publisher's table
    for the report.
    """

    concept: str
    nation: str
    basis: str
    source: str


#: Each nation's published per-authority totals (PolicyEngine/chronicle#415),
#: one measure for each nation and basis it covers.
UK_COUNCIL_TAX_PUBLISHED_MEASURES: tuple[PublishedCouncilTaxMeasure, ...] = (
    PublishedCouncilTaxMeasure(
        concept="mhclg.council_tax.net_collectable_debit",
        nation=ENGLAND,
        basis=AFTER_REDUCTION,
        source=(
            "MHCLG, Collection rates for Council Tax and non-domestic rates in "
            "England, 2025 to 2026, Table 6a: net collectable debit (QRC4 line 1)"
        ),
    ),
    PublishedCouncilTaxMeasure(
        concept="welshgov.council_tax.net_collectable_debit",
        nation=WALES,
        basis=AFTER_REDUCTION,
        source=(
            "Welsh Government, Council tax collection rates in Wales, Table 2: "
            "net collectable debit, net of the council tax reduction scheme "
            "(publisher note 3)"
        ),
    ),
    PublishedCouncilTaxMeasure(
        concept="scotgov.council_tax.income_after_ctr",
        nation=SCOTLAND,
        basis=AFTER_REDUCTION,
        source=(
            "Scottish Local Government Finance Statistics 2024-25, Table 2.8: "
            "council tax income after council tax reduction"
        ),
    ),
    PublishedCouncilTaxMeasure(
        concept="scotgov.council_tax_reduction.reduction_in_liability",
        nation=SCOTLAND,
        basis=REDUCTION,
        source=(
            "Scottish Local Government Finance Statistics 2024-25, Table 2.11: "
            "council tax reduction, final reduction in liability"
        ),
    ),
)

#: The codes ONS gave Barnsley and Sheffield in 2025, mapped to the April 2023
#: roster's codes the build's households carry (Chronicle's Table 9a package
#: prints the new codes, its Table 6a package the old).
UK_COUNCIL_TAX_CODE_CHANGES: Mapping[str, str] = MappingProxyType(
    {
        "E08000038": "E08000016",
        "E08000039": "E08000019",
    }
)

#: Provisional thresholds on the fold gap ``max(ratio, 1 / ratio) - 1``: the
#: plan leaves them open, so they are parameters and the report marks them
#: provisional until they are fixed before a run.
PROVISIONAL_REVIEW_GAP = 0.1
PROVISIONAL_FLAG_GAP = 0.25
#: Provisional: the largest share of a comparison's matched authorities the
#: report-only gate lets the flag fall on.
PROVISIONAL_MAXIMUM_FLAGGED_SHARE = 0.05

#: The published-totals table this check reads; a loader returns it.
PUBLISHED_TOTALS_COLUMNS: tuple[str, ...] = (
    "authority_code",
    "measure",
    "value",
    "source",
    "year",
)
#: The bill after reduction :func:`with_council_tax_after_reduction` writes.
COUNCIL_TAX_AFTER_REDUCTION_COLUMN = "council_tax_after_reduction"
_AUTHORITY_COLUMN = "local_authority_code"
_BILL_COLUMN = "council_tax"
_REBATE_COLUMN = "council_tax_rebate"
_WEIGHT_COLUMN = "household_weight"

WITHIN = "within"
REVIEW = "review"
FLAGGED = "flagged"
PUBLISHED_ONLY = "published_only"
MODELLED_ONLY = "modelled_only"
PUBLISHED_ZERO = "published_zero"
UK_COUNCIL_TAX_COLLECTION_STATUSES: tuple[str, ...] = (
    WITHIN,
    REVIEW,
    FLAGGED,
    PUBLISHED_ONLY,
    MODELLED_ONLY,
    PUBLISHED_ZERO,
)
_MATCHED_STATUSES = (WITHIN, REVIEW, FLAGGED)
_UNMATCHED_STATUSES = (PUBLISHED_ONLY, MODELLED_ONLY, PUBLISHED_ZERO)

#: Why a nation and basis is not compared: no measure is registered for it,
#: its registered measure has no published rows, or its rows are for other
#: years than the bills' and no :class:`YearCarry` carries them.
NO_PUBLISHED_MEASURE = "no published measure"
NO_PUBLISHED_ROWS_FOR_YEAR = "no published rows for the year compared"
PUBLISHED_YEAR_DIFFERS = "published for other years than the bills', with no carry"

#: Where the summary may go: the run directory, like the two tables, in every
#: case. It names authorities by status beside nation totals read from
#: survey households, so it leaves the run directory only after the check
#: below has run on every table the run publishes.
SUMMARY_SCOPE = "run directory only"
#: The check a summary must pass before it leaves the run directory.
SUMMARY_RELEASE_CHECK = (
    "workstream 10 of microcosm#1521: the disclosure pass through "
    "policyengine.disclosure, checked across all the tables a run publishes"
)

_STAGE = "The council tax collection check"
_NATION_COLUMNS: tuple[str, ...] = (
    "nation",
    "basis",
    "measure",
    "fiscal_year",
    "published_year",
    "carry_reason",
    "authorities",
    "authorities_matched",
    "modelled_total",
    "published_total",
    "matched_modelled_total",
    "matched_published_total",
    "matched_ratio",
    *UK_COUNCIL_TAX_COLLECTION_STATUSES,
    "below_floor",
    "dwelling_period",
    "second_or_empty_share",
)
_AUTHORITY_COLUMNS: tuple[str, ...] = (
    "authority_code",
    "nation",
    "basis",
    "measure",
    "fiscal_year",
    "published_year",
    "carry_factor",
    "recoded_from",
    "has_households",
    "has_published",
    "modelled_total",
    "published_before_carry",
    "published_total",
    "ratio",
    "fold_gap",
    "status",
    "dwelling_period",
    "chargeable_dwellings",
    "second_homes",
    "empty_homes",
    "second_or_empty_share",
    "source_households",
    "support_below_floor",
)
_LOCAL_AUTHORITY_LEVEL = "local_authority"
_FISCAL_YEAR = "fiscal_year"
_MONTH = "month"
_CALENDAR_YEAR = "calendar_year"


@dataclass(frozen=True)
class YearCarry:
    """A measure's published totals from another fiscal year, carried to the
    bills' year.

    ``measure`` is the registered concept it carries and ``published_year``
    the opening year of the published rows it reads. ``factor`` multiplies
    them: one positive number for every authority, or a mapping from each
    authority's code, as compared (after code changes), to its own, such as
    :func:`uk_council_tax_year_carries` builds from each authority's Band D
    and tax base. ``reason`` says where the factor comes from. A carry for a measure published for the bills' year answers
    no gap and is refused.
    """

    measure: str
    published_year: int
    factor: float | Mapping[str, float]
    reason: str


#: The roles of a nation's three dwelling counts: its chargeable dwellings,
#: and the second homes and the empty homes among them.
CHARGEABLE = "chargeable"
SECOND_HOMES = "second_homes"
EMPTY_HOMES = "empty_homes"
UK_COUNCIL_TAX_DWELLING_ROLES: tuple[str, ...] = (CHARGEABLE, SECOND_HOMES, EMPTY_HOMES)


@dataclass(frozen=True)
class DwellingCountMeasure:
    """One published per-authority count of chargeable dwellings.

    ``concept`` is the Chronicle source concept the loader selects and the
    dwelling-counts table's ``measure``; ``role`` says which of a nation's
    three counts it is; ``source`` names the publisher's table.
    """

    concept: str
    nation: str
    role: str
    source: str


@dataclass(frozen=True)
class DwellingCountPeriod:
    """Which count a nation's councils set a fiscal year's tax on.

    Each nation counts in the autumn before the year opens. Chronicle stamps
    a count by its month (``period_type`` ``"month"``, ``month`` of the year
    before) or by the fiscal year the return serves (``"fiscal_year"``).
    """

    period_type: str
    month: int | None = None

    def label(self, fiscal_year: int) -> str:
        """The count's period, as the dwelling-counts table writes it, for
        bills of ``fiscal_year``."""

        if self.period_type == _FISCAL_YEAR:
            return str(int(fiscal_year))
        if self.period_type != _MONTH or self.month is None:
            raise ValueError(f"No count period from {self!r}.")
        return f"{int(fiscal_year) - 1}-{self.month:02d}"


#: Each nation's count of chargeable dwellings and of the second homes and
#: empty homes among them, by authority (PolicyEngine/chronicle#262 and #435).
#: England and Wales count every chargeable empty home; Scotland counts those
#: empty for more than six months.
UK_COUNCIL_TAX_DWELLING_MEASURES: tuple[DwellingCountMeasure, ...] = (
    DwellingCountMeasure(
        concept="mhclg.council_taxbase.chargeable_dwellings",
        nation=ENGLAND,
        role=CHARGEABLE,
        source="MHCLG, Council Taxbase, line 4: chargeable dwellings",
    ),
    DwellingCountMeasure(
        concept="mhclg.council_taxbase.second_homes",
        nation=ENGLAND,
        role=SECOND_HOMES,
        source="MHCLG, Council Taxbase, line 11: second homes",
    ),
    DwellingCountMeasure(
        concept="mhclg.council_taxbase.empty_dwellings",
        nation=ENGLAND,
        role=EMPTY_HOMES,
        source="MHCLG, Council Taxbase, line 15: dwellings classed as empty",
    ),
    DwellingCountMeasure(
        concept="welshgov.council_tax_dwellings.all_chargeable_dwellings",
        nation=WALES,
        role=CHARGEABLE,
        source=(
            "Welsh Government, council tax dwellings (CT1), line A1: all "
            "chargeable dwellings"
        ),
    ),
    DwellingCountMeasure(
        concept="welshgov.council_tax_dwellings.total_chargeable_second_homes",
        nation=WALES,
        role=SECOND_HOMES,
        source=(
            "Welsh Government, council tax dwellings (CT1), line H8: total "
            "chargeable second homes"
        ),
    ),
    DwellingCountMeasure(
        concept="welshgov.council_tax_dwellings.total_chargeable_empty_properties",
        nation=WALES,
        role=EMPTY_HOMES,
        source=(
            "Welsh Government, council tax dwellings (CT1), line H7: total "
            "chargeable empty properties"
        ),
    ),
    DwellingCountMeasure(
        concept="scotgov.chargeable_dwellings_total",
        nation=SCOTLAND,
        role=CHARGEABLE,
        source="Scottish Government, CTAXBASE: number of chargeable dwellings",
    ),
    DwellingCountMeasure(
        concept="scotgov.council_tax.second_homes",
        nation=SCOTLAND,
        role=SECOND_HOMES,
        source="Scottish Government, Second homes and empty properties: second homes",
    ),
    DwellingCountMeasure(
        concept="scotgov.council_tax.empty_properties",
        nation=SCOTLAND,
        role=EMPTY_HOMES,
        source=(
            "Scottish Government, Second homes and empty properties: empty "
            "properties, empty for more than six months and liable for council tax"
        ),
    ),
)

#: The count each nation's councils set a fiscal year's tax on: MHCLG's
#: Council Taxbase of the October before the year, the Welsh CT1 return for
#: the year (counted at 31 October before it) and CTAXBASE's September
#: count before the year.
UK_COUNCIL_TAX_DWELLING_PERIODS: Mapping[str, DwellingCountPeriod] = MappingProxyType(
    {
        ENGLAND: DwellingCountPeriod(_MONTH, 10),
        WALES: DwellingCountPeriod(_FISCAL_YEAR),
        SCOTLAND: DwellingCountPeriod(_MONTH, 9),
    }
)

#: The dwelling-counts table this check reads; a loader returns it.
DWELLING_COUNTS_COLUMNS: tuple[str, ...] = (
    "authority_code",
    "measure",
    "value",
    "source",
    "period",
)


@dataclass(frozen=True)
class CarryBasis:
    """How one published measure is carried to the bills' fiscal year.

    Each authority's published total moves with the yield its councils set
    each year's tax to raise: its average Band D times its tax base in Band D
    equivalents. From the published year ``p`` to the bills' year ``t`` the
    factor is ``band_d(t) * base(t) / (band_d(p) * base(p))``.

    ``measure`` is the registered published measure it carries. ``band_d``
    is the concept of each authority's average Band D, a mean in GBP stamped
    by fiscal year. ``base`` is the concept of its tax base, a count summed
    over dwellings and stamped by ``base_period_type``, less ``base_less``
    when given: Scotland's council tax reduction in Band D equivalents is the
    count before the reduction less the count after it. A fiscal year reads
    the count its councils set that year's tax on, the rule
    :data:`UK_COUNCIL_TAX_DWELLING_PERIODS` follows: the count stamped
    ``base_year_offset`` years from the fiscal year's opening year.
    ``base_basis`` is the basis the base counts on; when it is not the
    measure's, the carry's reason says so. ``source`` names the tables.
    """

    measure: str
    band_d: str
    base: str
    base_basis: str
    source: str
    base_less: str | None = None
    base_period_type: str = _FISCAL_YEAR
    base_year_offset: int = 0


#: The carry basis of each registered published measure (PolicyEngine/
#: chronicle#493): England's and Wales's Band D for the billing authority's
#: area with the tax base each year's tax was set on, and Scotland's Band D
#: with CTAXBASE's September count before the year, after the council tax
#: reduction or of the reduction itself. England's Table 10 line 4 is after
#: the council tax reduction scheme and before the estimated collection
#: rate (PolicyEngine/chronicle#498); Wales's line E1 is before both.
UK_COUNCIL_TAX_CARRY_BASES: tuple[CarryBasis, ...] = (
    CarryBasis(
        measure="mhclg.council_tax.net_collectable_debit",
        band_d="mhclg.council_tax.average_band_d_billing_authority_area",
        base="mhclg.council_tax.band_d_equivalents_after_council_tax_reduction",
        base_basis=AFTER_REDUCTION,
        source=(
            "MHCLG, Council Tax levels set by local authorities in England, "
            "Table 10: line 17, average Band D council tax for the area of the "
            "billing authority, and line 4, the council tax base after the "
            "council tax reduction scheme"
        ),
    ),
    CarryBasis(
        measure="welshgov.council_tax.net_collectable_debit",
        band_d="welshgov.council_tax.average_band_d",
        base="welshgov.council_tax.band_d_equivalents_after_discounts",
        base_basis=BEFORE_REDUCTION,
        source=(
            "Welsh Government, Band D council tax for the billing authority "
            "area, and council tax dwellings (CT1) line E1: total Band D "
            "equivalent dwellings"
        ),
    ),
    CarryBasis(
        measure="scotgov.council_tax.income_after_ctr",
        band_d="scotgov.council_tax.average_band_d",
        base="scotgov.council_tax.band_d_equivalents_after_council_tax_reduction",
        base_basis=AFTER_REDUCTION,
        base_period_type=_CALENDAR_YEAR,
        base_year_offset=-1,
        source=(
            "Scottish Government, CTAS: average Band D council tax, and "
            "CTAXBASE: Band D equivalents after council tax reduction, counted "
            "in the September before the year"
        ),
    ),
    CarryBasis(
        measure="scotgov.council_tax_reduction.reduction_in_liability",
        band_d="scotgov.council_tax.average_band_d",
        base="scotgov.council_tax.band_d_equivalents",
        base_less="scotgov.council_tax.band_d_equivalents_after_council_tax_reduction",
        base_basis=REDUCTION,
        base_period_type=_CALENDAR_YEAR,
        base_year_offset=-1,
        source=(
            "Scottish Government, CTAS: average Band D council tax, and "
            "CTAXBASE: Band D equivalents before less after council tax "
            "reduction, counted in the September before the year"
        ),
    ),
)

#: The carry-facts table :func:`uk_council_tax_year_carries` reads; a loader
#: returns it. ``period`` is the year a fact is stamped by: a fiscal year's
#: opening year, or a calendar year where its basis reads one.
CARRY_FACTS_COLUMNS: tuple[str, ...] = (
    "authority_code",
    "measure",
    "value",
    "source",
    "period",
)


@dataclass(frozen=True)
class CollectionCheckThresholds:
    """The fold gaps above which an authority is for review, and flagged.

    An authority whose gap is at most ``review_gap`` is within; above it and
    at most ``flag_gap``, for review; above ``flag_gap``, flagged. The
    defaults are provisional (``provisional`` is carried into the report).
    """

    review_gap: float = PROVISIONAL_REVIEW_GAP
    flag_gap: float = PROVISIONAL_FLAG_GAP
    provisional: bool = True

    def __post_init__(self) -> None:
        for name in ("review_gap", "flag_gap"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a finite nonnegative number.")
        if self.review_gap > self.flag_gap:
            raise ValueError("review_gap must not exceed flag_gap.")

    def as_dict(self) -> dict[str, Any]:
        return {
            "review_gap": float(self.review_gap),
            "flag_gap": float(self.flag_gap),
            "provisional": bool(self.provisional),
            "gap": "max(ratio, 1 / ratio) - 1, ratio = modelled / published",
        }


@dataclass(frozen=True)
class CouncilTaxCollectionCheck:
    """The check's three outputs.

    ``authorities`` (one row per compared nation, basis and authority) and
    ``nations`` (one row per compared nation and basis) carry every figure
    and stay in the run directory. ``summary`` applies the disclosure floor
    when the source-household count ran, and stays in the run directory too
    until :data:`SUMMARY_RELEASE_CHECK` has run (:data:`SUMMARY_SCOPE`).
    """

    authorities: pd.DataFrame
    nations: pd.DataFrame
    summary: Mapping[str, Any]


def fold_gap(modelled: float, published: float) -> float:
    """How far apart a modelled and a published total are, either way round.

    ``max(r, 1 / r) - 1`` for ``r = modelled / published``: zero when they
    agree, and the same for a total twice the other whichever is larger.
    A modelled total of zero against a positive published one is infinitely
    far. Scaling both totals by one factor leaves the gap unchanged.
    """

    modelled = float(modelled)
    published = float(published)
    if not math.isfinite(published) or published <= 0:
        raise ValueError("A fold gap needs a finite positive published total.")
    if not math.isfinite(modelled) or modelled < 0:
        raise ValueError("A fold gap needs a finite nonnegative modelled total.")
    if modelled == 0:
        return math.inf
    return max(modelled, published) / min(modelled, published) - 1.0


def collection_status(gap: float, thresholds: CollectionCheckThresholds) -> str:
    """``within``, ``review`` or ``flagged`` for a fold gap."""

    gap = float(gap)
    if math.isnan(gap) or gap < 0:
        raise ValueError("A fold gap is a nonnegative number.")
    if gap <= thresholds.review_gap:
        return WITHIN
    if gap <= thresholds.flag_gap:
        return REVIEW
    return FLAGGED


def _nation(code: str) -> str:
    return _NATION_BY_LETTER[code[0]]


def _is_billing_authority(code: str) -> bool:
    return bool(_GSS_CODE.match(code)) and code[:3] in UK_BILLING_AUTHORITY_PREFIXES


def _is_integer_year(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _measure_register(
    measures: Sequence[PublishedCouncilTaxMeasure],
) -> dict[str, PublishedCouncilTaxMeasure]:
    by_concept: dict[str, PublishedCouncilTaxMeasure] = {}
    by_nation_basis: set[tuple[str, str]] = set()
    for measure in measures:
        if measure.nation not in UK_COUNCIL_TAX_NATIONS:
            raise ValueError(
                f"Measure {measure.concept!r}: nation {measure.nation!r} levies no "
                "council tax."
            )
        if measure.basis not in UK_COUNCIL_TAX_BASES:
            raise ValueError(
                f"Measure {measure.concept!r}: basis {measure.basis!r} is not one of "
                f"{UK_COUNCIL_TAX_BASES}."
            )
        if measure.concept in by_concept:
            raise ValueError(f"Measure {measure.concept!r} is registered twice.")
        key = (measure.nation, measure.basis)
        if key in by_nation_basis:
            raise ValueError(
                f"{measure.nation} has two published measures on the "
                f"{measure.basis} basis; a comparison needs exactly one."
            )
        by_concept[measure.concept] = measure
        by_nation_basis.add(key)
    return by_concept


def _code_changes(code_changes: Mapping[str, str]) -> dict[str, str]:
    changes = {str(old): str(new) for old, new in code_changes.items()}
    for old, new in changes.items():
        if not _is_billing_authority(old) or not _is_billing_authority(new):
            raise ValueError(
                f"Code change {old} -> {new} is not between billing authorities' "
                "GSS codes."
            )
        if old[0] != new[0]:
            raise ValueError(f"Code change {old} -> {new} crosses nations.")
        if old == new or new in changes:
            raise ValueError(
                f"Code change {old} -> {new} chains; map every code to its final "
                "code directly."
            )
    return changes


def published_totals_table(
    table: pd.DataFrame | Iterable[Mapping[str, Any]],
    *,
    measures: Sequence[PublishedCouncilTaxMeasure] = UK_COUNCIL_TAX_PUBLISHED_MEASURES,
) -> pd.DataFrame:
    """Validate a published-totals table and return it in canonical form.

    Columns ``authority_code``, ``measure``, ``value``, ``source`` and
    ``year`` (the fiscal year's opening year); others are kept. Refused: a
    code that is not a Great Britain billing authority's GSS code (a country
    total such as E92000001 would otherwise be read as one more authority and
    double its nation's published total), a measure outside
    ``measures``, a code in another nation than its measure's, a value that
    is not finite and nonnegative, a year that is not an integer, and two
    rows for one authority, measure and year.
    """

    register = _measure_register(measures)
    frame = _checked_rows(
        table,
        PUBLISHED_TOTALS_COLUMNS,
        {concept: measure.nation for concept, measure in register.items()},
        plural="Published totals",
        singular="published total",
        unregistered="with no registered basis",
    )
    # Chronicle may encode a year as digits. Check before casting so that
    # neither a Boolean nor a fractional period becomes a different year.
    if not all(
        _is_integer_year(year) or (isinstance(year, str) and year.isdecimal())
        for year in frame["year"]
    ):
        raise ValueError("Every published total needs an integer year.")
    frame["year"] = frame["year"].astype("int64")
    return _canonical(frame, PUBLISHED_TOTALS_COLUMNS, "year", "Published totals")


def _checked_rows(
    table: pd.DataFrame | Iterable[Mapping[str, Any]],
    columns: Sequence[str],
    nation_of: Mapping[str, str],
    *,
    plural: str,
    singular: str,
    unregistered: str,
) -> pd.DataFrame:
    """The checks a published-totals and a dwelling-counts table share.

    Refused: a missing column, a blank code, measure or source, a code that is
    not a Great Britain billing authority's GSS code (a country total such as
    E92000001 would otherwise be read as one more authority and double its
    nation's total), a measure outside ``nation_of``, a code in another nation
    than its measure's, and a value that is not finite and nonnegative.
    """

    frame = (
        table.copy() if isinstance(table, pd.DataFrame) else pd.DataFrame(list(table))
    )
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"The {plural.lower()} carry no {missing}.")
    for column in ("authority_code", "measure", "source"):
        values = frame[column].astype("string").str.strip()
        if values.isna().any() or values.eq("").any():
            raise ValueError(f"Every {singular} needs a nonblank {column}.")
        frame[column] = values
    bad_codes = sorted(
        {code for code in frame["authority_code"] if not _is_billing_authority(code)}
    )
    if bad_codes:
        raise ValueError(
            f"{plural} name codes that are not Great Britain billing "
            f"authorities' GSS codes ({', '.join(UK_BILLING_AUTHORITY_PREFIXES)}): "
            f"{bad_codes}."
        )
    unknown = sorted(set(frame["measure"]) - set(nation_of))
    if unknown:
        raise ValueError(f"{plural} carry measures {unregistered}: {unknown}.")
    misplaced = sorted(
        f"{code} ({measure})"
        for code, measure in zip(frame["authority_code"], frame["measure"], strict=True)
        if _nation(code) != nation_of[measure]
    )
    if misplaced:
        raise ValueError(
            f"{plural} place authorities in another nation than their "
            f"measure's: {misplaced}."
        )
    values = pd.to_numeric(frame["value"], errors="coerce").astype(float)
    bad_values = ~np.isfinite(values.to_numpy()) | (values.to_numpy() < 0)
    if bad_values.any():
        named = sorted(
            f"{code} ({measure})"
            for code, measure in zip(
                frame.loc[bad_values, "authority_code"],
                frame.loc[bad_values, "measure"],
                strict=True,
            )
        )
        raise ValueError(f"{plural} that are not finite and nonnegative: {named}.")
    frame["value"] = values
    return frame


def _canonical(
    frame: pd.DataFrame, columns: Sequence[str], period: str, plural: str
) -> pd.DataFrame:
    """Refuse two rows for one authority, measure and period; sort the rest."""

    keys = ["authority_code", "measure", period]
    repeated = frame.loc[frame.duplicated(keys, keep=False), keys]
    if len(repeated):
        named = sorted(
            {
                f"{row.authority_code} ({row.measure}, {getattr(row, period)})"
                for row in repeated.itertuples()
            }
        )
        raise ValueError(
            f"{plural} repeat an authority, measure and {period}: {named}."
        )
    ordered = [*columns] + [column for column in frame.columns if column not in columns]
    return frame.loc[:, ordered].sort_values(keys, kind="stable").reset_index(drop=True)


def _dwelling_register(
    measures: Sequence[DwellingCountMeasure],
) -> dict[str, DwellingCountMeasure]:
    """The dwelling measures by concept; each nation needs all three roles."""

    by_concept: dict[str, DwellingCountMeasure] = {}
    roles: dict[str, set[str]] = {}
    for measure in measures:
        if measure.nation not in UK_COUNCIL_TAX_NATIONS:
            raise ValueError(
                f"Dwelling measure {measure.concept!r}: nation {measure.nation!r} "
                "levies no council tax."
            )
        if measure.role not in UK_COUNCIL_TAX_DWELLING_ROLES:
            raise ValueError(
                f"Dwelling measure {measure.concept!r}: role {measure.role!r} is not "
                f"one of {UK_COUNCIL_TAX_DWELLING_ROLES}."
            )
        if measure.concept in by_concept:
            raise ValueError(
                f"Dwelling measure {measure.concept!r} is registered twice."
            )
        if measure.role in roles.setdefault(measure.nation, set()):
            raise ValueError(
                f"{measure.nation} has two dwelling counts in the {measure.role} role."
            )
        by_concept[measure.concept] = measure
        roles[measure.nation].add(measure.role)
    short = sorted(
        nation
        for nation, held in roles.items()
        if held != set(UK_COUNCIL_TAX_DWELLING_ROLES)
    )
    if short:
        raise ValueError(
            f"{short} lack one of the dwelling counts {UK_COUNCIL_TAX_DWELLING_ROLES}; "
            "a share needs all three."
        )
    return by_concept


def dwelling_counts_table(
    table: pd.DataFrame | Iterable[Mapping[str, Any]],
    *,
    measures: Sequence[DwellingCountMeasure] = UK_COUNCIL_TAX_DWELLING_MEASURES,
) -> pd.DataFrame:
    """Validate a dwelling-counts table and return it in canonical form.

    Columns ``authority_code``, ``measure`` (a registered concept),
    ``value`` (a count of dwellings), ``source`` and ``period``, the count's
    period as :meth:`DwellingCountPeriod.label` writes it; others are kept.
    Refused, beyond the published totals' code, measure, nation and value
    checks: a blank period, and two rows for one authority, measure and
    period.
    """

    register = _dwelling_register(measures)
    frame = _checked_rows(
        table,
        DWELLING_COUNTS_COLUMNS,
        {concept: measure.nation for concept, measure in register.items()},
        plural="Dwelling counts",
        singular="dwelling count",
        unregistered="with no registered role",
    )
    periods = frame["period"].astype("string").str.strip()
    if periods.isna().any() or periods.eq("").any():
        raise ValueError("Every dwelling count needs a nonblank period.")
    frame["period"] = periods.astype(str)
    return _canonical(frame, DWELLING_COUNTS_COLUMNS, "period", "Dwelling counts")


def _published_row(
    row: Mapping[str, Any], concepts: frozenset[str]
) -> dict[str, Any] | None:
    """A vendored-shape Chronicle fact as a published-totals row, or None."""

    concept = str(row.get("concept") or "")
    geography = row.get("geography") or {}
    if concept not in concepts or geography.get("level") != _LOCAL_AUTHORITY_LEVEL:
        return None
    period = row.get("period") or {}
    layout = row.get("layout") or {}
    where = f"{concept} for {geography.get('id')!r}"
    if row.get("unit") != "gbp" or row.get("aggregation") != "sum":
        raise ValueError(f"{where} is not a sum in GBP.")
    if period.get("type") != _FISCAL_YEAR:
        raise ValueError(f"{where} is not stamped by a fiscal year.")
    value = row.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} has a non-numeric value.")
    return {
        "authority_code": geography.get("id"),
        "measure": concept,
        "value": float(value),
        "source": layout.get("record_set_id"),
        "year": period.get("value"),
        "geography_vintage": geography.get("vintage"),
    }


def published_totals_from_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    measures: Sequence[PublishedCouncilTaxMeasure] = UK_COUNCIL_TAX_PUBLISHED_MEASURES,
) -> pd.DataFrame:
    """The published-totals table from vendored-shape Chronicle rows.

    ``rows`` are rows as
    :func:`~microcosm.build.uk_runtime.ledger_fact_vendoring.vendored_rows`
    returns them, which refuses a resource vendored from a feed other than
    the committed pin, or as
    :func:`~microcosm.build.uk_runtime.ledger_fact_vendoring.vendor_row`
    writes them. The local-authority rows of the registered measures'
    concepts are kept, and must be fiscal-year sums in GBP (the feed's values
    carry their publisher's scale already); the nation and class rows and
    other concepts are left out. Rows holding no local-authority row of a
    registered measure are refused: a wrong file or a selection that missed
    must not read as a table with nothing to compare.
    """

    concepts = frozenset(_measure_register(measures))
    kept = [
        row
        for row in (_published_row(fact, concepts) for fact in rows)
        if row is not None
    ]
    if not kept:
        raise ValueError(
            "The rows hold no local-authority total of a registered measure "
            f"({sorted(concepts)})."
        )
    return published_totals_table(pd.DataFrame(kept), measures=measures)


def load_published_council_tax_totals(
    path: str | Path,
    *,
    measures: Sequence[PublishedCouncilTaxMeasure] = UK_COUNCIL_TAX_PUBLISHED_MEASURES,
    expected_sha256: str | None = None,
    pin: UKChronicleFeed | None = None,
) -> pd.DataFrame:
    """Read the published per-authority totals from a local file.

    Three forms, by suffix, none fetched:

    - ``.json``: a vendored Chronicle facts resource
      (``kind: uk_vendored_ledger_facts``), as
      ``tools/vendor_uk_ledger_facts.py`` writes one. Its recorded feed must
      match ``pin`` (by default the committed ``uk/chronicle_feed.json``)
      before a row is read, as
      :func:`~microcosm.build.uk_runtime.ledger_fact_vendoring.vendored_rows`
      requires of a packaged resource;
    - ``.jsonl``: Chronicle consumer facts, one per line, such as the pinned
      feed's artifact or an extract of it, each normalised by
      :func:`~microcosm.build.uk_runtime.ledger_fact_vendoring.vendor_row`.
      This form carries no feed record: pass the pin's ``facts_sha256`` as
      ``expected_sha256`` to tie the full artifact to the pin;
    - ``.csv``: the published-totals table itself.

    The two Chronicle forms are read by :func:`published_totals_from_rows`.
    A file holding no row of a registered measure is refused in every form.
    ``expected_sha256``, when given, must match the file's digest before
    anything is read.
    """

    path = Path(path)
    _check_digest(path, expected_sha256)
    if path.suffix.lower() == ".csv":
        table = pd.read_csv(
            path, dtype={"authority_code": str, "measure": str, "source": str}
        )
        table = published_totals_table(table, measures=measures)
        if table.empty:
            raise ValueError(f"{path.name} holds no published total.")
        return table
    facts = _chronicle_facts(path, frozenset(_measure_register(measures)), pin=pin)
    try:
        return published_totals_from_rows(facts, measures=measures)
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error


def _dwelling_row(
    row: Mapping[str, Any], register: Mapping[str, DwellingCountMeasure]
) -> dict[str, Any] | None:
    """A vendored-shape Chronicle fact as a dwelling-counts row, or None.

    Only an authority's all-dwellings total is kept: a row split by band or
    any other dimension is one part of it.
    """

    concept = str(row.get("concept") or "")
    geography = row.get("geography") or {}
    if (
        concept not in register
        or geography.get("level") != _LOCAL_AUTHORITY_LEVEL
        or row.get("dimensions")
    ):
        return None
    period = row.get("period") or {}
    layout = row.get("layout") or {}
    where = f"{concept} for {geography.get('id')!r}"
    if row.get("unit") != "count" or row.get("aggregation") != "sum":
        raise ValueError(f"{where} is not a count of dwellings.")
    stamp = UK_COUNCIL_TAX_DWELLING_PERIODS[register[concept].nation].period_type
    if period.get("type") != stamp:
        raise ValueError(
            f"{where} is stamped by {period.get('type')!r}, not by {stamp!r}."
        )
    value = row.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} has a non-numeric value.")
    return {
        "authority_code": geography.get("id"),
        "measure": concept,
        "value": float(value),
        "source": layout.get("record_set_id"),
        "period": str(period.get("value")),
        "geography_vintage": geography.get("vintage"),
    }


def dwelling_counts_from_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    measures: Sequence[DwellingCountMeasure] = UK_COUNCIL_TAX_DWELLING_MEASURES,
) -> pd.DataFrame:
    """The dwelling-counts table from vendored-shape Chronicle rows.

    As :func:`published_totals_from_rows`: the local-authority totals of the
    registered concepts are kept, and must be counts summed over dwellings,
    stamped as their nation's counts are
    (:data:`UK_COUNCIL_TAX_DWELLING_PERIODS`). Rows holding none are refused.
    """

    register = _dwelling_register(measures)
    kept = [
        row
        for row in (_dwelling_row(fact, register) for fact in rows)
        if row is not None
    ]
    if not kept:
        raise ValueError(
            "The rows hold no local-authority count of a registered dwelling "
            f"measure ({sorted(register)})."
        )
    return dwelling_counts_table(pd.DataFrame(kept), measures=measures)


def load_council_tax_dwelling_counts(
    path: str | Path,
    *,
    measures: Sequence[DwellingCountMeasure] = UK_COUNCIL_TAX_DWELLING_MEASURES,
    expected_sha256: str | None = None,
    pin: UKChronicleFeed | None = None,
) -> pd.DataFrame:
    """Read the per-authority dwelling counts from a local file.

    The three forms :func:`load_published_council_tax_totals` reads: a
    vendored Chronicle facts resource checked against ``pin``, Chronicle
    consumer facts (the pinned feed's artifact holds every registered
    count), or a CSV of the dwelling-counts table itself.
    """

    path = Path(path)
    _check_digest(path, expected_sha256)
    if path.suffix.lower() == ".csv":
        table = pd.read_csv(
            path,
            dtype={"authority_code": str, "measure": str, "source": str, "period": str},
        )
        table = dwelling_counts_table(table, measures=measures)
        if table.empty:
            raise ValueError(f"{path.name} holds no dwelling count.")
        return table
    facts = _chronicle_facts(path, frozenset(_dwelling_register(measures)), pin=pin)
    try:
        return dwelling_counts_from_rows(facts, measures=measures)
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error


def _check_digest(path: Path, expected_sha256: str | None) -> None:
    if expected_sha256 is None:
        return
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"{path.name}: sha256 {digest} is not {expected_sha256}.")


def _chronicle_facts(
    path: Path, concepts: frozenset[str], *, pin: UKChronicleFeed | None
) -> Iterable[Mapping[str, Any]]:
    """The facts of a vendored resource (``.json``) or consumer facts (``.jsonl``)."""

    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("kind") != VENDORED_RESOURCE_KIND:
            raise ValueError(f"{path.name} is not a vendored Chronicle facts resource.")
        if payload.get("row_count") != len(payload.get("rows", ())):
            raise ValueError(f"{path.name}: row_count disagrees with the rows carried.")
        verify_vendored_resource_feed_identity(payload, pin=pin)
        return payload["rows"]
    if suffix == ".jsonl":
        return _consumer_facts(path, concepts)
    raise ValueError(f"{path.name}: read a .json, .jsonl or .csv file.")


def _consumer_facts(
    path: Path, concepts: frozenset[str]
) -> Iterable[Mapping[str, Any]]:
    """The registered concepts' consumer facts in a JSON-lines file, in order.

    A line is parsed in full only when it names one of ``concepts``, so the
    pinned feed's artifact is read in one pass.
    """

    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip() or not any(concept in line for concept in concepts):
                continue
            fact = json.loads(line)
            concept = (fact.get("observed_measure") or {}).get("source_concept")
            if concept in concepts:
                yield vendor_row(fact)


def with_council_tax_after_reduction(
    household: pd.DataFrame,
    *,
    bill_column: str = _BILL_COLUMN,
    rebate_column: str = _REBATE_COLUMN,
    out_column: str = COUNCIL_TAX_AFTER_REDUCTION_COLUMN,
) -> pd.DataFrame:
    """The household table with the bill after reduction added.

    ``max(council_tax - council_tax_rebate, 0)``: the expression
    ``council_tax_localise`` keeps the FRS bill by, applied to the localised
    columns, whose rebate the stage caps at the bill.
    """

    missing = [c for c in (bill_column, rebate_column) if c not in household]
    if missing:
        raise ValueError(f"The household table carries no {missing}.")
    bill = household[bill_column].to_numpy(dtype=float)
    rebate = household[rebate_column].to_numpy(dtype=float)
    out = copy_for_pandas_writes(household)
    with fragmentation_warnings_silenced():
        out[out_column] = np.maximum(bill - rebate, 0.0)
    return out


def _amounts(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame:
        raise ValueError(f"The household table carries no {column!r}.")
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{column!r} must be finite and nonnegative on every row.")
    return values


def _positive_factor(value: object, where: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        raise ValueError(f"{where} must be a finite positive number, not {value!r}.")
    return float(value)


def _carry_register(
    carries: Sequence[YearCarry],
    register: Mapping[str, PublishedCouncilTaxMeasure],
) -> dict[str, YearCarry]:
    """The carries by measure, each checked on its own terms.

    Refused: a carry for an unregistered measure, two for one measure, a
    published year that is not an integer, a blank reason, and a factor (or
    one authority's factor) that is not finite and positive. Whether the
    carry is needed and names a published year is checked against the rows.
    """

    by_measure: dict[str, YearCarry] = {}
    for carry in carries:
        if not isinstance(carry, YearCarry):
            raise TypeError(f"A carry is a YearCarry, not {type(carry).__name__}.")
        if carry.measure not in register:
            raise ValueError(
                f"A carry names {carry.measure!r}, which is not a registered measure."
            )
        if carry.measure in by_measure:
            raise ValueError(f"{carry.measure} has two carries.")
        if not _is_integer_year(carry.published_year):
            raise ValueError(
                f"The carry for {carry.measure} must name the published fiscal year "
                f"by its opening year as an integer, not {carry.published_year!r}."
            )
        if not isinstance(carry.reason, str) or not carry.reason.strip():
            raise ValueError(f"The carry for {carry.measure} needs a reason.")
        if isinstance(carry.factor, Mapping):
            if not carry.factor:
                raise ValueError(
                    f"The carry for {carry.measure} gives no authority a factor."
                )
            for code, factor in carry.factor.items():
                _positive_factor(factor, f"The carry for {carry.measure} at {code!r}")
        else:
            _positive_factor(carry.factor, f"The carry for {carry.measure}")
        by_measure[carry.measure] = carry
    return by_measure


def _fiscal_year_rows(
    published: pd.DataFrame,
    register: Mapping[str, PublishedCouncilTaxMeasure],
    fiscal_year: int,
    carries: Mapping[str, YearCarry],
) -> tuple[pd.DataFrame, dict[str, int], list[dict[str, Any]]]:
    """Each measure's rows for the bills' year, or for the year its carry reads.

    Returns the rows kept, the year each kept measure is read at, and a
    not-compared entry for each measure published for other years only with
    no carry. A carry for a measure published for ``fiscal_year`` answers no
    gap, and a carry naming a year with no published rows reads nothing: both
    are refused.
    """

    present: dict[str, list[int]] = {
        str(concept): sorted({int(year) for year in rows["year"]})
        for concept, rows in published.groupby("measure", sort=True)
    }
    kept: list[pd.DataFrame] = []
    read_at: dict[str, int] = {}
    differs: list[dict[str, Any]] = []
    for concept in sorted(register):
        years = present.get(concept, [])
        carry = carries.get(concept)
        if fiscal_year in years:
            if carry is not None:
                raise ValueError(
                    f"{concept} is published for {fiscal_year}, the bills' year, so "
                    "its carry answers no gap; drop the carry."
                )
            year = fiscal_year
        elif carry is not None:
            if int(carry.published_year) not in years:
                raise ValueError(
                    f"The carry for {concept} reads {carry.published_year}, which has "
                    f"no published rows; it is published for {years}."
                )
            year = int(carry.published_year)
        else:
            if years:
                measure = register[concept]
                differs.append(
                    {
                        "nation": measure.nation,
                        "basis": measure.basis,
                        "measure": concept,
                        "fiscal_year": fiscal_year,
                        "published_years": years,
                        "reason": PUBLISHED_YEAR_DIFFERS,
                    }
                )
            continue
        kept.append(
            published.loc[
                (published["measure"] == concept) & (published["year"] == year)
            ]
        )
        read_at[concept] = year
    rows = pd.concat(kept, ignore_index=True) if kept else published.iloc[0:0]
    return rows, read_at, differs


def _carry_factors(
    published: pd.DataFrame, carries: Mapping[str, YearCarry]
) -> np.ndarray:
    """Each published row's carry factor, by its code after code changes.

    A per-authority carry must name exactly the codes its measure is compared
    on: a code it misses would be compared at the published year's level,
    and one it adds is a code with no published row.
    """

    factors = np.ones(len(published), dtype=float)
    for concept, carry in carries.items():
        mask = (published["measure"] == concept).to_numpy()
        if isinstance(carry.factor, Mapping):
            codes = set(published.loc[mask, "authority_code"])
            named = set(carry.factor)
            if named != codes:
                raise ValueError(
                    f"The carry for {concept} must give each authority it is "
                    "compared on (after code changes) a factor: missing "
                    f"{sorted(codes - named)}, not published {sorted(named - codes)}."
                )
            factors[mask] = [
                float(carry.factor[code])
                for code in published.loc[mask, "authority_code"]
            ]
        else:
            factors[mask] = float(carry.factor)
    return factors


def _carry_record(carry: YearCarry | None) -> dict[str, Any] | None:
    """A carry as the summary prints it: the factor, or ``per authority``."""

    if carry is None:
        return None
    return {
        "published_year": int(carry.published_year),
        "factor": (
            "per authority (see the authority table)"
            if isinstance(carry.factor, Mapping)
            else float(carry.factor)
        ),
        "reason": carry.reason.strip(),
    }


@dataclass(frozen=True)
class _CarryConcept:
    """What a carry basis reads one concept's facts as."""

    nation: str
    unit: str
    aggregation: str
    period_type: str


_CARRY_PERIOD_TYPES: tuple[str, ...] = (_FISCAL_YEAR, _CALENDAR_YEAR)
#: Two record sets restate one figure when they agree to one part in a
#: million: StatsWales's Band D series prints six decimals where the Welsh
#: levels table keeps full precision, a difference far below a penny.
_RESTATED_TOLERANCE = 1e-6
_BASIS_WORDS: Mapping[str, str] = MappingProxyType(
    {
        BEFORE_REDUCTION: "before the council tax reduction",
        AFTER_REDUCTION: "after the council tax reduction",
        REDUCTION: "the council tax reduction itself",
    }
)


def _carry_basis_register(
    bases: Sequence[CarryBasis],
    register: Mapping[str, PublishedCouncilTaxMeasure],
) -> dict[str, CarryBasis]:
    """The carry bases by measure, each checked on its own terms.

    Refused: a basis for a measure ``register`` does not hold, two for one
    measure, a basis outside :data:`UK_COUNCIL_TAX_BASES`, a base stamped by
    other than a fiscal or a calendar year, an offset that is not an integer,
    a blank or repeated concept, and a blank source.
    """

    by_measure: dict[str, CarryBasis] = {}
    for basis in bases:
        if not isinstance(basis, CarryBasis):
            raise TypeError(
                f"A carry basis is a CarryBasis, not {type(basis).__name__}."
            )
        if basis.measure not in register:
            raise ValueError(
                f"A carry basis names {basis.measure!r}, which is not a registered "
                "measure; pass bases for the measures you register."
            )
        if basis.measure in by_measure:
            raise ValueError(f"{basis.measure} has two carry bases.")
        if basis.base_basis not in UK_COUNCIL_TAX_BASES:
            raise ValueError(
                f"The carry basis of {basis.measure}: basis {basis.base_basis!r} is "
                f"not one of {UK_COUNCIL_TAX_BASES}."
            )
        if basis.base_period_type not in _CARRY_PERIOD_TYPES:
            raise ValueError(
                f"The carry basis of {basis.measure}: a base is stamped by one of "
                f"{_CARRY_PERIOD_TYPES}, not {basis.base_period_type!r}."
            )
        if not _is_integer_year(basis.base_year_offset):
            raise ValueError(
                f"The carry basis of {basis.measure}: base_year_offset must be an "
                f"integer, not {basis.base_year_offset!r}."
            )
        concepts = [basis.band_d, basis.base]
        if basis.base_less is not None:
            concepts.append(basis.base_less)
        if len(set(concepts)) != len(concepts) or any(
            not isinstance(concept, str) or not concept.strip() for concept in concepts
        ):
            raise ValueError(
                f"The carry basis of {basis.measure} needs distinct, nonblank "
                f"concepts, not {concepts}."
            )
        if not isinstance(basis.source, str) or not basis.source.strip():
            raise ValueError(f"The carry basis of {basis.measure} needs a source.")
        by_measure[basis.measure] = basis
    return by_measure


def _carry_concepts(
    bases: Mapping[str, CarryBasis],
    register: Mapping[str, PublishedCouncilTaxMeasure],
) -> dict[str, _CarryConcept]:
    """Each concept the carry bases read, as they read it; one concept, one way.

    A Band D is a mean in GBP stamped by fiscal year; a base, or what is taken
    from it, a count summed over dwellings, stamped as its basis says.
    """

    concepts: dict[str, _CarryConcept] = {}
    for basis in bases.values():
        nation = register[basis.measure].nation
        reads = [(basis.band_d, _CarryConcept(nation, "gbp", "mean", _FISCAL_YEAR))]
        reads.extend(
            (concept, _CarryConcept(nation, "count", "sum", basis.base_period_type))
            for concept in (basis.base, basis.base_less)
            if concept is not None
        )
        for concept, reading in reads:
            held = concepts.setdefault(concept, reading)
            if held != reading:
                raise ValueError(
                    f"The carry bases read {concept} two ways: {held} and {reading}."
                )
    return concepts


def _carry_reads(
    bases: Sequence[CarryBasis],
    measures: Sequence[PublishedCouncilTaxMeasure],
) -> tuple[
    dict[str, PublishedCouncilTaxMeasure],
    dict[str, CarryBasis],
    dict[str, _CarryConcept],
]:
    register = _measure_register(measures)
    basis_of = _carry_basis_register(bases, register)
    return register, basis_of, _carry_concepts(basis_of, register)


def carry_facts_table(
    table: pd.DataFrame | Iterable[Mapping[str, Any]],
    *,
    bases: Sequence[CarryBasis] = UK_COUNCIL_TAX_CARRY_BASES,
    measures: Sequence[PublishedCouncilTaxMeasure] = UK_COUNCIL_TAX_PUBLISHED_MEASURES,
) -> pd.DataFrame:
    """Validate a carry-facts table and return it in canonical form.

    Columns ``authority_code``, ``measure`` (a concept a carry basis reads),
    ``value``, ``source`` and ``period`` (:data:`CARRY_FACTS_COLUMNS`); others
    are kept. Refused, beyond the published totals' code, measure, nation and
    value checks: a period that is not an integer, and two rows for one
    authority, measure and period.
    """

    _, _, concepts = _carry_reads(bases, measures)
    frame = _checked_rows(
        table,
        CARRY_FACTS_COLUMNS,
        {concept: reading.nation for concept, reading in concepts.items()},
        plural="Carry facts",
        singular="carry fact",
        unregistered="that no carry basis reads",
    )
    if not all(
        _is_integer_year(period) or (isinstance(period, str) and period.isdecimal())
        for period in frame["period"]
    ):
        raise ValueError("Every carry fact needs an integer period.")
    frame["period"] = frame["period"].astype("int64")
    return _canonical(frame, CARRY_FACTS_COLUMNS, "period", "Carry facts")


def _carry_fact_row(
    row: Mapping[str, Any], concepts: Mapping[str, _CarryConcept]
) -> dict[str, Any] | None:
    """A vendored-shape Chronicle fact as a carry-facts row, or None.

    Only an authority's figure for its whole area is kept: a row split by band
    or any other dimension is one part of it.
    """

    concept = str(row.get("concept") or "")
    geography = row.get("geography") or {}
    if (
        concept not in concepts
        or geography.get("level") != _LOCAL_AUTHORITY_LEVEL
        or row.get("dimensions")
    ):
        return None
    reading = concepts[concept]
    period = row.get("period") or {}
    layout = row.get("layout") or {}
    where = f"{concept} for {geography.get('id')!r}"
    if row.get("unit") != reading.unit or row.get("aggregation") != reading.aggregation:
        raise ValueError(
            f"{where} is a {row.get('aggregation')!r} in {row.get('unit')!r}, not a "
            f"{reading.aggregation!r} in {reading.unit!r}."
        )
    if period.get("type") != reading.period_type:
        raise ValueError(
            f"{where} is stamped by {period.get('type')!r}, not by "
            f"{reading.period_type!r}."
        )
    value = row.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} has a non-numeric value.")
    return {
        "authority_code": geography.get("id"),
        "measure": concept,
        "value": float(value),
        "source": layout.get("record_set_id"),
        "period": period.get("value"),
        "geography_vintage": geography.get("vintage"),
    }


def _restated_once(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per authority, concept and period.

    Two record sets may restate one figure, such as a Band D in a levels
    table and in a longer series. The figure is kept once, naming both, when
    they agree to :data:`_RESTATED_TOLERANCE`, with the value of the record
    set whose name sorts first; it is refused when they do not.
    """

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["authority_code"]), str(row["measure"]), str(row["period"]))
        grouped.setdefault(key, []).append(dict(row))
    kept: list[dict[str, Any]] = []
    clashes: list[str] = []
    for key, group in grouped.items():
        if len(group) == 1:
            kept.append(group[0])
            continue
        if not all(
            isinstance(row["source"], str) and row["source"].strip() for row in group
        ):
            raise ValueError("Every carry fact needs a nonblank source.")
        group.sort(key=lambda row: row["source"])
        first = group[0]
        if not all(
            math.isclose(row["value"], first["value"], rel_tol=_RESTATED_TOLERANCE)
            for row in group[1:]
        ):
            clashes.append(
                f"{key[0]} ({key[1]}, {key[2]}): "
                + ", ".join(f"{row['value']:g} in {row['source']}" for row in group)
            )
            continue
        first["source"] = ",".join(row["source"] for row in group)
        kept.append(first)
    if clashes:
        raise ValueError(f"Record sets restate carry facts differently: {clashes}.")
    return kept


def carry_facts_from_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    bases: Sequence[CarryBasis] = UK_COUNCIL_TAX_CARRY_BASES,
    measures: Sequence[PublishedCouncilTaxMeasure] = UK_COUNCIL_TAX_PUBLISHED_MEASURES,
) -> pd.DataFrame:
    """The carry-facts table from vendored-shape Chronicle rows.

    As :func:`published_totals_from_rows`: the local-authority rows of the
    concepts the carry bases read are kept, and each must be what its basis
    reads it as (:class:`CarryBasis`). A figure two record sets restate is
    kept once if they agree and refused if they do not. Rows holding no such
    fact are refused.
    """

    _, _, concepts = _carry_reads(bases, measures)
    kept = [
        row
        for row in (_carry_fact_row(fact, concepts) for fact in rows)
        if row is not None
    ]
    if not kept:
        raise ValueError(
            "The rows hold no local-authority fact a carry basis reads "
            f"({sorted(concepts)})."
        )
    return carry_facts_table(_restated_once(kept), bases=bases, measures=measures)


def load_council_tax_carry_facts(
    path: str | Path,
    *,
    bases: Sequence[CarryBasis] = UK_COUNCIL_TAX_CARRY_BASES,
    measures: Sequence[PublishedCouncilTaxMeasure] = UK_COUNCIL_TAX_PUBLISHED_MEASURES,
    expected_sha256: str | None = None,
    pin: UKChronicleFeed | None = None,
) -> pd.DataFrame:
    """Read each authority's Band D and tax base facts from a local file.

    The three forms :func:`load_published_council_tax_totals` reads: a
    vendored Chronicle facts resource checked against ``pin``, Chronicle
    consumer facts (the pinned feed's artifact holds every concept the
    default bases read), or a CSV of the carry-facts table itself.
    """

    path = Path(path)
    _check_digest(path, expected_sha256)
    if path.suffix.lower() == ".csv":
        table = pd.read_csv(
            path, dtype={"authority_code": str, "measure": str, "source": str}
        )
        table = carry_facts_table(table, bases=bases, measures=measures)
        if table.empty:
            raise ValueError(f"{path.name} holds no carry fact.")
        return table
    _, _, concepts = _carry_reads(bases, measures)
    facts = _chronicle_facts(path, frozenset(concepts), pin=pin)
    try:
        return carry_facts_from_rows(facts, bases=bases, measures=measures)
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error


def _fiscal_label(year: int) -> str:
    """A fiscal year as its publishers print it: 2026 is ``2026-27``."""

    return f"{year}-{(year + 1) % 100:02d}"


def _nearest_year(years: Sequence[int], fiscal_year: int) -> int:
    """The published year nearest the bills' year, the later one on a tie."""

    return min(years, key=lambda year: (abs(year - fiscal_year), -year))


def _yields(
    facts: pd.DataFrame,
    basis: CarryBasis,
    fiscal_year: int,
    codes: Sequence[str],
    changes: Mapping[str, str],
) -> tuple[dict[str, float], list[str]]:
    """Each compared authority's Band D times its tax base for bills of
    ``fiscal_year``, and what is missing or not positive.

    The base is read at the count the year's tax was set on. Yields add where
    Band D does not, so the codes a change merges are summed after each is
    priced on its own Band D.
    """

    base_period = fiscal_year + int(basis.base_year_offset)
    parts = [(basis.band_d, fiscal_year), (basis.base, base_period)]
    if basis.base_less is not None:
        parts.append((basis.base_less, base_period))
    wanted = set(codes)
    held: list[dict[str, float]] = []
    for concept, period in parts:
        rows = facts.loc[(facts["measure"] == concept) & (facts["period"] == period)]
        held.append(
            {
                str(code): float(value)
                for code, value in zip(
                    rows["authority_code"], rows["value"], strict=True
                )
                if changes.get(str(code), str(code)) in wanted
            }
        )
    sources = set().union(*held)
    problems = [
        f"{code} has no {concept} at {period}"
        for (concept, period), values in zip(parts, held, strict=True)
        for code in sorted(sources - set(values))
    ]
    problems.extend(
        f"{code} has no Band D or base for {_fiscal_label(fiscal_year)}"
        for code in sorted(wanted - {changes.get(source, source) for source in sources})
    )
    yields: dict[str, float] = {}
    for code in sorted(sources):
        if any(code not in values for values in held):
            continue
        band_d = held[0][code]
        base = held[1][code] - (held[2][code] if len(held) == 3 else 0.0)
        if not (band_d > 0 and base > 0):
            problems.append(
                f"{code} has a Band D of {band_d:g} and a base of {base:g} for "
                f"{_fiscal_label(fiscal_year)}; a yield must be positive"
            )
            continue
        target = changes.get(code, code)
        yields[target] = yields.get(target, 0.0) + band_d * base
    return yields, problems


def _carry_reason(
    basis: CarryBasis,
    measure: PublishedCouncilTaxMeasure,
    published_year: int,
    fiscal_year: int,
) -> str:
    """The carry's rule, years and tables, and the basis it crosses, if any."""

    reason = (
        "Each authority's Band D times its tax base, "
        f"{_fiscal_label(fiscal_year)} over {_fiscal_label(published_year)}: "
        f"{basis.source}."
    )
    if basis.base_basis != measure.basis:
        reason += (
            f" The base counts {_BASIS_WORDS[basis.base_basis]} and the published "
            f"total {_BASIS_WORDS[measure.basis]}, so the carry keeps the share "
            f"between them at its {_fiscal_label(published_year)} level."
        )
    return reason


def uk_council_tax_year_carries(
    carry_facts: pd.DataFrame | Iterable[Mapping[str, Any]],
    published: pd.DataFrame | Iterable[Mapping[str, Any]],
    *,
    fiscal_year: int,
    bases: Sequence[CarryBasis] = UK_COUNCIL_TAX_CARRY_BASES,
    measures: Sequence[PublishedCouncilTaxMeasure] = UK_COUNCIL_TAX_PUBLISHED_MEASURES,
    code_changes: Mapping[str, str] = UK_COUNCIL_TAX_CODE_CHANGES,
    published_years: Mapping[str, int] | None = None,
) -> tuple[YearCarry, ...]:
    """The carries that bring each published measure to the bills' year.

    A measure is carried when it has a carry basis and published rows, none
    of them for ``fiscal_year``. A measure published for the bills' year, or
    not at all, gets no carry; the check reports the second. The carry reads
    the published year nearest ``fiscal_year`` (the later one on a tie), or
    ``published_years[measure]``. Each authority the measure is compared on
    that year, after ``code_changes``, gets the factor
    ``band_d(t) * base(t) / (band_d(p) * base(p))`` from ``carry_facts``
    (:func:`load_council_tax_carry_facts`), with the base read at the count
    each year's tax was set on (:class:`CarryBasis`).

    Refused, all at once: an authority missing a Band D or a base it needs,
    and a yield that is not positive. Pass the result to
    :func:`uk_council_tax_collection_check` as ``carries``, with the same
    ``fiscal_year``, ``measures`` and ``code_changes``.
    """

    if not _is_integer_year(fiscal_year):
        raise ValueError(
            "fiscal_year must name the bills' fiscal year by its opening year as "
            f"an integer, not {fiscal_year!r}."
        )
    fiscal_year = int(fiscal_year)
    register, basis_of, _ = _carry_reads(bases, measures)
    changes = _code_changes(code_changes)
    published = published_totals_table(published, measures=measures)
    facts = carry_facts_table(carry_facts, bases=bases, measures=measures)
    _refuse_clashes(published, changes, "year", "Published totals")
    _refuse_clashes(facts, changes, "period", "Carry facts")
    chosen = dict(published_years or {})
    unknown = sorted(set(chosen) - set(basis_of))
    if unknown:
        raise ValueError(
            f"published_years names measures with no carry basis: {unknown}."
        )
    carries: list[YearCarry] = []
    problems: list[str] = []
    for concept in sorted(basis_of):
        rows = published.loc[published["measure"] == concept]
        years = sorted({int(year) for year in rows["year"]})
        if not years or fiscal_year in years:
            if concept in chosen:
                raise ValueError(
                    f"published_years names {concept}, which needs no carry to "
                    f"{fiscal_year}: it is published for {years}."
                )
            continue
        year = chosen.get(concept, _nearest_year(years, fiscal_year))
        if not _is_integer_year(year) or int(year) not in years:
            raise ValueError(
                f"The carry for {concept} cannot read {year!r}: it is published "
                f"for {years}."
            )
        year = int(year)
        codes = sorted(
            {
                changes.get(str(code), str(code))
                for code in rows.loc[rows["year"] == year, "authority_code"]
            }
        )
        before, before_problems = _yields(
            facts, basis_of[concept], year, codes, changes
        )
        after, after_problems = _yields(
            facts, basis_of[concept], fiscal_year, codes, changes
        )
        if before_problems or after_problems:
            problems.extend(
                f"{concept}: {problem}"
                for problem in (*before_problems, *after_problems)
            )
            continue
        carries.append(
            YearCarry(
                measure=concept,
                published_year=year,
                factor={code: after[code] / before[code] for code in codes},
                reason=_carry_reason(
                    basis_of[concept], register[concept], year, fiscal_year
                ),
            )
        )
    if problems:
        raise ValueError(f"The carry facts cannot carry every measure: {problems}.")
    return tuple(carries)


def _dwelling_shares(
    dwellings: pd.DataFrame | None,
    *,
    measures: Sequence[DwellingCountMeasure],
    periods: Mapping[str, DwellingCountPeriod],
    fiscal_year: int,
    changes: Mapping[str, str],
    applied: list[dict[str, str]],
) -> tuple[dict[str, dict[str, float]], dict[str, str], dict[str, list[str]]]:
    """Each authority's dwelling counts for the bills' year, after code changes.

    Returns, by authority, its counts by role; by nation, the count period
    read; and by nation, the record sets read. The counts are the ones each
    nation's councils set the year's tax on (``periods``). Two old codes
    merging into one are summed, a code printed beside the code it changes
    to is refused, and so are second and empty homes exceeding an
    authority's chargeable dwellings.
    """

    if dwellings is None:
        return {}, {}, {}
    register = _dwelling_register(measures)
    table = dwelling_counts_table(dwellings, measures=measures)
    missing = sorted(set(UK_COUNCIL_TAX_NATIONS) - set(periods))
    if missing:
        raise ValueError(f"No dwelling count period for {missing}.")
    period_of = {nation: periods[nation].label(fiscal_year) for nation in periods}
    nation_of = table["measure"].map(lambda concept: register[concept].nation)
    table = table.loc[table["period"].to_numpy() == nation_of.map(period_of).to_numpy()]
    _refuse_clashes(table, changes, "period", "Dwelling counts")
    table = table.assign(
        authority_code=_recode(table["authority_code"], changes, "dwellings", applied)
    )
    counts: dict[str, dict[str, float]] = {}
    for (code, concept), rows in table.groupby(
        ["authority_code", "measure"], sort=True
    ):
        counts.setdefault(str(code), {})[register[str(concept)].role] = math.fsum(
            rows["value"]
        )
    over = sorted(
        code
        for code, held in counts.items()
        if CHARGEABLE in held
        and held.get(SECOND_HOMES, 0.0) + held.get(EMPTY_HOMES, 0.0) > held[CHARGEABLE]
    )
    if over:
        raise ValueError(
            "Second homes and empty homes exceed the chargeable dwellings of "
            f"{over}: the counts are not of one stock."
        )
    sources: dict[str, list[str]] = {}
    for concept, rows in table.groupby("measure", sort=True):
        sources.setdefault(register[str(concept)].nation, []).extend(rows["source"])
    return (
        counts,
        {nation: period_of[nation] for nation in UK_COUNCIL_TAX_NATIONS},
        {nation: sorted(set(names)) for nation, names in sources.items()},
    )


def _share(held: Mapping[str, float] | None) -> float:
    """Second and empty homes over chargeable dwellings; NaN without all three."""

    if not held or any(role not in held for role in UK_COUNCIL_TAX_DWELLING_ROLES):
        return math.nan
    if held[CHARGEABLE] <= 0:
        return math.nan
    return (held[SECOND_HOMES] + held[EMPTY_HOMES]) / held[CHARGEABLE]


def _nation_share(counts: Mapping[str, Mapping[str, float]], nation: str) -> float:
    """A nation's share over its authorities that carry all three counts."""

    held = [
        roles
        for code, roles in counts.items()
        if _nation(code) == nation and math.isfinite(_share(roles))
    ]
    chargeable = math.fsum(roles[CHARGEABLE] for roles in held)
    if chargeable <= 0:
        return math.nan
    return (
        math.fsum(roles[SECOND_HOMES] + roles[EMPTY_HOMES] for roles in held)
        / chargeable
    )


def _recode(
    codes: pd.Series, changes: Mapping[str, str], side: str, applied: list[dict]
) -> pd.Series:
    present = sorted(set(pd.unique(codes)) & set(changes))
    applied.extend({"from": old, "to": changes[old], "side": side} for old in present)
    if not present:
        return codes
    return codes.replace({old: changes[old] for old in present})


def _refuse_clashes(
    table: pd.DataFrame, changes: Mapping[str, str], period: str, plural: str
) -> None:
    """Refuse a code change onto a code the same measure and period already has.

    Two old codes merging into a new one are summed; an old code mapped onto a
    code printed beside it would count one authority twice.
    """

    clashes = []
    for (concept, when), rows in table.groupby(["measure", period], sort=True):
        present = set(rows["authority_code"])
        clashes.extend(
            f"{old} -> {changes[old]} ({concept}, {when})"
            for old in sorted(present & set(changes))
            if changes[old] in present
        )
    if clashes:
        raise ValueError(f"{plural} print both codes of a code change: {clashes}.")


def _merged_codes(applied: Sequence[Mapping[str, str]]) -> dict[str, str]:
    merged: dict[str, set[str]] = {}
    for change in applied:
        merged.setdefault(change["to"], set()).add(change["from"])
    return {code: ",".join(sorted(olds)) for code, olds in merged.items()}


def _json_float(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _authority_row(
    code: str,
    *,
    nation: str,
    basis: str,
    measure: PublishedCouncilTaxMeasure,
    fiscal_year: int,
    published_year: int,
    modelled_total: float | None,
    published: tuple[float, float, float] | None,
    dwellings: Mapping[str, float] | None,
    dwelling_period: str | None,
    sources_count: int | None,
    recoded_from: str,
    thresholds: CollectionCheckThresholds,
) -> dict[str, Any]:
    """One authority's totals, ratio, fold gap, status and dwelling share.

    ``modelled_total`` is None when no household row carries the authority,
    ``published`` (the total before its carry, the carry's factor and the
    total compared) when no published row does; each is then listed, as NaN,
    not read as zero. ``dwellings``
    holds its counts by role, None without them. ``sources_count`` is None
    when no count ran; an authority is below the floor when one or two source
    households carry it, the receipts' rule for a withheld figure.
    """

    ratio = gap = math.nan
    before, factor, published_total = (
        (math.nan, math.nan, None) if published is None else published
    )
    if modelled_total is None:
        status = PUBLISHED_ONLY
    elif published_total is None:
        status = MODELLED_ONLY
    elif published_total == 0:
        status = PUBLISHED_ZERO
    else:
        ratio = modelled_total / published_total
        gap = fold_gap(modelled_total, published_total)
        status = collection_status(gap, thresholds)
    held = dwellings or {}
    return {
        "authority_code": code,
        "nation": nation,
        "basis": basis,
        "measure": measure.concept,
        "fiscal_year": fiscal_year,
        "published_year": published_year,
        "carry_factor": float(factor),
        "recoded_from": recoded_from,
        "has_households": modelled_total is not None,
        "has_published": published_total is not None,
        "modelled_total": (
            math.nan if modelled_total is None else float(modelled_total)
        ),
        "published_before_carry": float(before),
        "published_total": (
            math.nan if published_total is None else float(published_total)
        ),
        "ratio": ratio,
        "fold_gap": gap,
        "status": status,
        "dwelling_period": dwelling_period,
        "chargeable_dwellings": held.get(CHARGEABLE, math.nan),
        "second_homes": held.get(SECOND_HOMES, math.nan),
        "empty_homes": held.get(EMPTY_HOMES, math.nan),
        "second_or_empty_share": _share(dwellings),
        "source_households": sources_count,
        "support_below_floor": _thin(sources_count),
    }


def _thin(sources: int | None) -> bool | None:
    """Whether a figure rests on one or two source households (None: not counted)."""

    return None if sources is None else 0 < sources < UK_DISCLOSURE_FLOOR


def _source_households_by_label(
    source_ids: np.ndarray, labels: np.ndarray, weights: np.ndarray, count: int
) -> list[int]:
    """Count positive-weight sources in contiguous blocks of authority rows.

    Sorting once avoids scanning the whole frame for each authority.
    """

    order = np.argsort(labels, kind="stable")
    order = order[weights[order] > 0]
    bounds = np.searchsorted(labels[order], np.arange(count + 1))
    ids = source_ids[order]
    return [
        distinct_carriers(ids[bounds[label] : bounds[label + 1]])
        for label in range(count)
    ]


def _reported(value: float, *, withheld: bool) -> float | str | None:
    """A summary figure: withheld, or a JSON number (None when not finite)."""

    return UK_WITHHELD if withheld else _json_float(value)


def uk_council_tax_collection_check(
    household: pd.DataFrame,
    published: pd.DataFrame,
    *,
    thresholds: CollectionCheckThresholds | None = None,
    measures: Sequence[PublishedCouncilTaxMeasure] = UK_COUNCIL_TAX_PUBLISHED_MEASURES,
    code_changes: Mapping[str, str] = UK_COUNCIL_TAX_CODE_CHANGES,
    fiscal_year: int,
    carries: Sequence[YearCarry] = (),
    dwellings: pd.DataFrame | None = None,
    dwelling_measures: Sequence[
        DwellingCountMeasure
    ] = UK_COUNCIL_TAX_DWELLING_MEASURES,
    dwelling_periods: Mapping[
        str, DwellingCountPeriod
    ] = UK_COUNCIL_TAX_DWELLING_PERIODS,
    authority_column: str = _AUTHORITY_COLUMN,
    before_column: str = _BILL_COLUMN,
    after_column: str = COUNCIL_TAX_AFTER_REDUCTION_COLUMN,
    weight_column: str = _WEIGHT_COLUMN,
    count_source_households: bool | None = None,
) -> CouncilTaxCollectionCheck:
    """Compare each authority's modelled council tax with its published total.

    ``household`` has one row per household: its assigned authority's GSS
    code, its bill before and after council tax reduction, and its weight
    (:func:`with_council_tax_after_reduction` adds the bill after reduction
    from a build's ``council_tax`` and ``council_tax_rebate``). Every Great
    Britain row needs a code: a frame whose households carry no area cannot
    be checked by authority, and a missing code is refused, never dropped.

    ``published`` is the published-totals table
    (:func:`load_published_council_tax_totals`). ``fiscal_year`` is the
    bills' fiscal year, by its opening year: each measure is compared on its
    rows for that year. A measure published for other years only is not
    compared (:data:`PUBLISHED_YEAR_DIFFERS`, with the years it is published
    for) unless ``carries`` holds a :class:`YearCarry` for it; it is then
    compared on the carried year's rows times the carry's factor.

    ``dwellings`` is the dwelling-counts table
    (:func:`load_council_tax_dwelling_counts`). With it, each authority row
    carries the counts its councils set the year's tax on
    (``dwelling_periods``) and the share of its chargeable dwellings that
    are second homes or empty homes; nothing is judged on that share.

    ``count_source_households`` counts each authority's distinct source
    households; by default it does so when the table carries
    ``household_id`` and ``source_household_id``. The count withholds what
    rests on one or two source households; the summary stays in the run
    directory either way (:data:`SUMMARY_SCOPE`).

    ``authorities`` and ``nations`` carry every figure and stay in the run
    directory; ``summary`` applies the floor (see the module docstring).
    """

    thresholds = thresholds or CollectionCheckThresholds()
    if not _is_integer_year(fiscal_year):
        raise ValueError(
            "fiscal_year must name the bills' fiscal year by its opening year as "
            f"an integer, not {fiscal_year!r}."
        )
    fiscal_year = int(fiscal_year)
    register = _measure_register(measures)
    changes = _code_changes(code_changes)
    carry_of = _carry_register(carries, register)
    published = published_totals_table(published, measures=measures)
    published, read_at, differs = _fiscal_year_rows(
        published, register, fiscal_year, carry_of
    )
    applied: list[dict[str, str]] = []

    # Published side: recode, sum any authorities a change merges, then carry.
    _refuse_clashes(published, changes, "year", "Published totals")
    published = published.assign(
        authority_code=_recode(
            published["authority_code"], changes, "published", applied
        )
    )
    factors = _carry_factors(published, carry_of)
    published = published.assign(
        carry_factor=factors, carried=published["value"].to_numpy() * factors
    )
    published_values: dict[tuple[str, str], tuple[float, float, float]] = {}
    published_sources: dict[str, list[str]] = {}
    for (code, concept), rows in published.groupby(
        ["authority_code", "measure"], sort=True
    ):
        # One factor per code: a per-authority carry names codes after the
        # code changes, so the rows a change merges share it.
        published_values[(str(code), str(concept))] = (
            math.fsum(rows["value"]),
            float(rows["carry_factor"].iloc[0]),
            math.fsum(rows["carried"]),
        )
        published_sources.setdefault(str(concept), []).extend(rows["source"])
    dwelling_counts, dwelling_period, dwelling_sources = _dwelling_shares(
        dwellings,
        measures=dwelling_measures,
        periods=dwelling_periods,
        fiscal_year=fiscal_year,
        changes=changes,
        applied=applied,
    )

    # Household side.
    if authority_column not in household:
        raise ValueError(f"The household table carries no {authority_column!r}.")
    raw_codes = household[authority_column]
    if raw_codes.isna().any():
        raise ValueError(
            f"{authority_column!r} is missing on some rows: the check reads each "
            "household's assigned authority and drops none."
        )
    codes = raw_codes.astype(str).str.strip()
    bad = sorted(
        code
        for code in pd.unique(codes)
        if not (
            _is_billing_authority(code) or (code[:1] == "N" and _GSS_CODE.match(code))
        )
    )
    if bad:
        raise ValueError(
            f"{authority_column!r} holds codes that are not billing authorities' "
            f"GSS codes: {bad}."
        )
    great_britain = codes.str[0].ne("N").to_numpy()
    rows = household.loc[great_britain]
    codes = _recode(codes.loc[great_britain], changes, "households", applied)
    weights = _amounts(rows, weight_column)
    before = _amounts(rows, before_column)
    after = _amounts(rows, after_column)
    if (after > before).any():
        raise ValueError(
            f"{after_column!r} exceeds {before_column!r} on some rows: a reduction "
            "is never negative."
        )
    amounts = {
        BEFORE_REDUCTION: before,
        AFTER_REDUCTION: after,
        REDUCTION: before - after,
    }
    # One label per authority, so a dense build's rows are grouped by integer
    # comparisons rather than one string comparison per row and authority.
    labels, uniques = pd.factorize(codes.to_numpy(), sort=True)
    authority_codes = [str(code) for code in uniques]
    authority_nation = np.array(
        [UK_COUNCIL_TAX_NATIONS.index(_nation(code)) for code in authority_codes],
        dtype=np.int64,
    )
    row_nation = authority_nation[labels]
    authority_totals = {
        basis: dict(
            zip(
                authority_codes,
                np.bincount(
                    labels, weights=weights * values, minlength=len(authority_codes)
                ).tolist(),
                strict=True,
            )
        )
        for basis, values in amounts.items()
    }

    count = (
        SOURCE_HOUSEHOLD_COLUMN in household and "household_id" in household
        if count_source_households is None
        else bool(count_source_households)
    )
    support: dict[str, int] = {}
    source_ids: np.ndarray | None = None
    if count:
        if "household_id" not in rows or SOURCE_HOUSEHOLD_COLUMN not in rows:
            raise ValueError(
                "Counting source households needs household_id and "
                f"{SOURCE_HOUSEHOLD_COLUMN} on the household table."
            )
        source_ids = source_household_ids(rows, stage=_STAGE)
        # The lineage reader rejects nulls. Blank text also drops out of
        # distinct_carriers and could make a supported cell look empty.
        if source_ids.dtype.kind in "OUS" and any(
            isinstance(key, str) and not key.strip() for key in source_ids
        ):
            raise ValueError(f"{SOURCE_HOUSEHOLD_COLUMN} is blank on some rows.")
        support = dict(
            zip(
                authority_codes,
                _source_households_by_label(
                    source_ids, labels, weights, len(authority_codes)
                ),
                strict=True,
            )
        )
    label_of = {code: label for label, code in enumerate(authority_codes)}

    def group_below_floor(group: Iterable[str]) -> bool:
        """Only a group of small cells can need a joint source count."""

        if source_ids is None:
            return False
        supported = [code for code in group if support.get(code)]
        if not supported or any(
            support[code] >= UK_DISCLOSURE_FLOOR for code in supported
        ):
            return False
        if len(supported) == 1:
            return True
        # Clones of the same source can carry several authorities.
        mask = np.isin(labels, [label_of[code] for code in supported])
        return distinct_count(source_ids, mask, weights) < UK_DISCLOSURE_FLOOR

    merged = _merged_codes(applied)
    differs_by_measure = {item["measure"]: item for item in differs}
    authority_rows: list[dict[str, Any]] = []
    nation_rows: list[dict[str, Any]] = []
    compared: list[dict[str, Any]] = []
    not_compared: list[dict[str, Any]] = []
    for index, nation in enumerate(UK_COUNCIL_TAX_NATIONS):
        nation_mask = row_nation == index
        modelled_codes = {
            code
            for code, code_nation in zip(authority_codes, authority_nation, strict=True)
            if code_nation == index
        }
        nation_below_floor = group_below_floor(modelled_codes)
        period = dwelling_period.get(nation)
        # The nation's share from its published counts alone, so it says
        # nothing about which authorities carry survey households.
        nation_share = _nation_share(dwelling_counts, nation)
        for basis in UK_COUNCIL_TAX_BASES:
            measure = next(
                (
                    m
                    for m in register.values()
                    if m.nation == nation and m.basis == basis
                ),
                None,
            )
            if measure is None:
                not_compared.append(
                    {"nation": nation, "basis": basis, "reason": NO_PUBLISHED_MEASURE}
                )
                continue
            if measure.concept in differs_by_measure:
                not_compared.append(dict(differs_by_measure[measure.concept]))
                continue
            published_codes = {
                code for code, concept in published_values if concept == measure.concept
            }
            if not published_codes:
                not_compared.append(
                    {
                        "nation": nation,
                        "basis": basis,
                        "measure": measure.concept,
                        "fiscal_year": fiscal_year,
                        "reason": NO_PUBLISHED_ROWS_FOR_YEAR,
                    }
                )
                continue
            published_year = read_at[measure.concept]
            carry = carry_of.get(measure.concept)
            sources = sorted(set(published_sources[measure.concept]))
            rows_here = [
                _authority_row(
                    code,
                    nation=nation,
                    basis=basis,
                    measure=measure,
                    fiscal_year=fiscal_year,
                    published_year=published_year,
                    modelled_total=authority_totals[basis].get(code),
                    published=published_values.get((code, measure.concept)),
                    dwellings=dwelling_counts.get(code),
                    dwelling_period=period,
                    sources_count=support.get(code, 0) if count else None,
                    recoded_from=merged.get(code, ""),
                    thresholds=thresholds,
                )
                for code in sorted(modelled_codes | published_codes)
            ]
            authority_rows.extend(rows_here)
            matched = [row for row in rows_here if row["status"] in _MATCHED_STATUSES]
            matched_m = math.fsum(row["modelled_total"] for row in matched)
            matched_p = math.fsum(row["published_total"] for row in matched)
            matched_ratio = matched_m / matched_p if matched_p > 0 else math.nan
            # The nation's totals straight from its rows, so a row lost on the
            # way to the authority table shows as a difference.
            modelled_nation = float(
                np.dot(weights[nation_mask], amounts[basis][nation_mask])
            )
            published_nation = math.fsum(
                published.loc[published["measure"] == measure.concept, "carried"]
            )
            all_counts = {
                status: sum(row["status"] == status for row in rows_here)
                for status in UK_COUNCIL_TAX_COLLECTION_STATUSES
            }
            below_floor = [
                row["authority_code"]
                for row in rows_here
                if row["support_below_floor"] is True
            ]
            nation_rows.append(
                {
                    "nation": nation,
                    "basis": basis,
                    "measure": measure.concept,
                    "fiscal_year": fiscal_year,
                    "published_year": published_year,
                    "carry_reason": "" if carry is None else carry.reason.strip(),
                    "authorities": len(rows_here),
                    "authorities_matched": len(matched),
                    "modelled_total": modelled_nation,
                    "published_total": published_nation,
                    "matched_modelled_total": matched_m,
                    "matched_published_total": matched_p,
                    "matched_ratio": matched_ratio,
                    **all_counts,
                    "below_floor": len(below_floor) if count else None,
                    "dwelling_period": period,
                    "second_or_empty_share": nation_share,
                }
            )

            # The summary: a below-floor authority is listed under below_floor
            # alone, and a nation figure is withheld when it, or what the
            # published totals give back from it by difference, rests on one
            # or two source households.
            reportable = [
                row for row in rows_here if row["support_below_floor"] is not True
            ]
            by_status: dict[str, list[str]] = {
                status: [] for status in UK_COUNCIL_TAX_COLLECTION_STATUSES
            }
            for row in reportable:
                by_status[row["status"]].append(row["authority_code"])
            counts = {status: len(codes_) for status, codes_ in by_status.items()}
            matched_codes = [row["authority_code"] for row in matched]
            remainder_codes = [
                row["authority_code"]
                for row in rows_here
                if row["has_households"] and row["status"] not in _MATCHED_STATUSES
            ]
            withhold_nation = nation_below_floor or group_below_floor(remainder_codes)
            withhold_ratio = group_below_floor(matched_codes)
            compared.append(
                {
                    "nation": nation,
                    "basis": basis,
                    "measure": measure.concept,
                    "measure_source": measure.source,
                    "fiscal_year": fiscal_year,
                    "published_year": published_year,
                    "carry": _carry_record(carry),
                    "sources": sources,
                    "authorities": len(rows_here),
                    "authorities_matched": sum(
                        counts[status] for status in _MATCHED_STATUSES
                    ),
                    "counts": counts,
                    "modelled_total": _reported(
                        modelled_nation, withheld=withhold_nation
                    ),
                    "published_total": _json_float(published_nation),
                    "matched_ratio": _reported(matched_ratio, withheld=withhold_ratio),
                    # Codes by status: names of authorities, never a figure.
                    **{
                        status: list(codes_)
                        for status, codes_ in by_status.items()
                        if status != WITHIN
                    },
                    "below_floor": below_floor if count else None,
                    # Published dwelling counts only: the nation's share and
                    # the reportable authorities the counts leave out.
                    "dwelling_period": period,
                    "dwelling_sources": dwelling_sources.get(nation, [])
                    if dwellings is not None
                    else None,
                    "second_or_empty_share": _json_float(nation_share),
                    "without_dwelling_counts": [
                        row["authority_code"]
                        for row in reportable
                        if not math.isfinite(row["second_or_empty_share"])
                    ]
                    if dwellings is not None
                    else None,
                }
            )

    authorities = pd.DataFrame(authority_rows, columns=list(_AUTHORITY_COLUMNS))
    # Typed even when empty, so an empty table reads like a full one.
    authorities = authorities.astype(
        {
            "fiscal_year": "int64",
            "published_year": "int64",
            "carry_factor": float,
            "has_households": bool,
            "has_published": bool,
            "modelled_total": float,
            "published_before_carry": float,
            "published_total": float,
            "ratio": float,
            "fold_gap": float,
            "chargeable_dwellings": float,
            "second_homes": float,
            "empty_homes": float,
            "second_or_empty_share": float,
            "source_households": "Int64",
            "support_below_floor": "boolean",
        }
    )
    nations = pd.DataFrame(nation_rows, columns=list(_NATION_COLUMNS)).astype(
        {
            "fiscal_year": "int64",
            "published_year": "int64",
            "authorities": "int64",
            "authorities_matched": "int64",
            "modelled_total": float,
            "published_total": float,
            "matched_modelled_total": float,
            "matched_published_total": float,
            "matched_ratio": float,
            **{status: "int64" for status in UK_COUNCIL_TAX_COLLECTION_STATUSES},
            "below_floor": "Int64",
            "second_or_empty_share": float,
        }
    )
    summary = {
        "check": UK_COUNCIL_TAX_COLLECTION_CHECK,
        "method": UK_COUNCIL_TAX_COLLECTION_METHOD,
        "fiscal_year": fiscal_year,
        "thresholds": thresholds.as_dict(),
        "disclosure_checked": bool(count),
        "disclosure_floor_source_households": UK_DISCLOSURE_FLOOR if count else None,
        "withheld": UK_WITHHELD if count else None,
        # The summary names authorities by status beside nation totals read
        # from survey households. The floor is one part of its check; the
        # joint check of every table the run publishes is the other.
        "summary_scope": SUMMARY_SCOPE,
        "summary_release_check": SUMMARY_RELEASE_CHECK,
        "per_authority_table": "run directory only",
        "nation_table": "run directory only",
        "dwelling_counts": dwellings is not None,
        "carries": [
            {"measure": concept, **(_carry_record(carry_of[concept]) or {})}
            for concept in sorted(carry_of)
        ],
        "compared": compared,
        "not_compared": not_compared,
        "recodes": sorted(
            (change for change in applied if not _thin(support.get(change["to"]))),
            key=lambda change: (change["side"], change["from"]),
        ),
        "excluded": {
            NORTHERN_IRELAND: "domestic rates, not council tax",
        },
    }
    return CouncilTaxCollectionCheck(
        authorities=authorities, nations=nations, summary=summary
    )


def council_tax_collection_gate(
    summary: Mapping[str, Any],
    *,
    maximum_flagged_share: float = PROVISIONAL_MAXIMUM_FLAGGED_SHARE,
    allow_unmatched: bool = False,
    allow_uncompared_measures: bool = False,
) -> GateResult:
    """Report-only: something was compared, the flag falls on few authorities.

    Fails when nothing was compared; unless ``allow_uncompared_measures``,
    when a registered measure has no published rows, or is published for
    other years than the bills' with no carry (a wrong file, year or
    vendoring selection would otherwise pass with no evidence); and for a
    compared nation and basis, when the share of its matched authorities
    that are flagged exceeds ``maximum_flagged_share``, when no authority is
    matched, or, unless ``allow_unmatched``, when any authority is published
    only, modelled only or published at zero. Nothing is judged on the
    dwelling shares.

    The gate reads the summary's counts and lists, which leave out a
    below-floor authority, so a status the summary withholds never moves the
    gate. Its details stay in the run directory like the summary; without a
    disclosure check they also omit codes and withhold the matched ratio.
    """

    if (
        isinstance(maximum_flagged_share, bool)
        or not isinstance(maximum_flagged_share, (int, float))
        or not 0 <= maximum_flagged_share <= 1
    ):
        raise ValueError("maximum_flagged_share must lie in [0, 1].")
    named = summary.get("disclosure_checked") is True
    failures: list[str] = []
    comparisons: list[dict[str, Any]] = []
    entries = list(summary.get("compared", ()))
    if not entries:
        failures.append(
            "Nothing was compared: no registered measure has published rows for "
            "the bills' year or a carry to it."
        )
    for entry in entries:
        read = (
            f"{entry['fiscal_year']}"
            if entry.get("carry") is None
            else f"{entry['fiscal_year']}, carried from {entry['published_year']}"
        )
        label = f"{entry['nation']} {entry['basis']} ({entry['measure']}, {read})"
        matched = int(entry["authorities_matched"])
        flagged = list(entry.get(FLAGGED, ()))
        share = len(flagged) / matched if matched else None
        unmatched = sorted(
            code for status in _UNMATCHED_STATUSES for code in entry.get(status, ())
        )
        below_floor = entry.get("below_floor")
        if not matched:
            reach = " at or above the disclosure floor" if below_floor else ""
            failures.append(
                f"{label}: no authority{reach} has both a modelled and a published "
                "total."
            )
        elif share > maximum_flagged_share:
            failures.append(
                f"{label}: {len(flagged)} of {matched} matched authorities flagged "
                f"({share:.3f}, above {maximum_flagged_share:.3f})"
                + (f": {flagged}." if named else ".")
            )
        if unmatched and not allow_unmatched:
            failures.append(
                f"{label}: {len(unmatched)} authorities without a pair"
                + (f": {unmatched}." if named else ".")
            )
        comparisons.append(
            {
                "nation": entry["nation"],
                "basis": entry["basis"],
                "measure": entry["measure"],
                "fiscal_year": entry["fiscal_year"],
                "published_year": entry["published_year"],
                "carry": entry.get("carry"),
                "counts": dict(entry["counts"]),
                "below_floor": None if below_floor is None else len(below_floor),
                "flagged_share": share,
                "matched_ratio": entry.get("matched_ratio") if named else UK_WITHHELD,
            }
        )
    not_compared = [dict(item) for item in summary.get("not_compared", ())]
    for reason in (NO_PUBLISHED_ROWS_FOR_YEAR, PUBLISHED_YEAR_DIFFERS):
        missing = sorted(
            f"{item['nation']} {item['basis']} ({item.get('measure')})"
            for item in not_compared
            if item.get("reason") == reason
        )
        if missing and not allow_uncompared_measures:
            failures.append(f"Registered measures with {reason}: {missing}.")
    return GateResult(
        name=UK_COUNCIL_TAX_COLLECTION_CHECK,
        passed=not failures,
        failures=tuple(failures),
        details={
            "thresholds": dict(summary.get("thresholds") or {}),
            "maximum_flagged_share": float(maximum_flagged_share),
            "allow_unmatched": bool(allow_unmatched),
            "allow_uncompared_measures": bool(allow_uncompared_measures),
            "fiscal_year": summary.get("fiscal_year"),
            "disclosure_checked": named,
            "summary_scope": summary.get("summary_scope", SUMMARY_SCOPE),
            "summary_release_check": summary.get(
                "summary_release_check", SUMMARY_RELEASE_CHECK
            ),
            "comparisons": comparisons,
            "not_compared": not_compared,
            "recodes": [dict(item) for item in summary.get("recodes", ())]
            if named
            else [],
        },
    )
