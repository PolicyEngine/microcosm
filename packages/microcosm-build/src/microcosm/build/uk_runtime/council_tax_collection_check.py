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
resident household to carry them in the model (D8).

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
With ``household_id`` and ``source_household_id``, the check counts distinct
sources with positive weight using
:func:`~microcosm.build.uk_runtime.receipt_counts.distinct_carriers`.
The summary lists authorities supported by one or two sources only under
``below_floor``. Their statuses contribute to neither counts nor gate decisions.
The summary withholds a nation's modelled total if the nation or its unmatched
remainder falls below the floor, and the matched ratio if the matched group
does. Without a source count the summary and gate also stay in the run directory.

:func:`load_published_council_tax_totals` reads the published totals from a
local file: a vendored Chronicle facts resource (checked against the
committed feed pin), a consumer-facts JSON-lines file, or a CSV of the table
this check reads. It fetches nothing, and refuses a file that holds no row of
a registered measure. :func:`published_totals_from_rows` turns the rows
:func:`~microcosm.build.uk_runtime.ledger_fact_vendoring.vendored_rows`
returns into the same table. :func:`council_tax_collection_gate` reads the
summary as a report-only gate, and fails when nothing was compared.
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

__all__ = [
    "AFTER_REDUCTION",
    "BEFORE_REDUCTION",
    "COUNCIL_TAX_AFTER_REDUCTION_COLUMN",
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
    "PUBLISHED_ZERO",
    "REDUCTION",
    "REVIEW",
    "SCOTLAND",
    "UK_BILLING_AUTHORITY_PREFIXES",
    "UK_COUNCIL_TAX_BASES",
    "UK_COUNCIL_TAX_CODE_CHANGES",
    "UK_COUNCIL_TAX_COLLECTION_CHECK",
    "UK_COUNCIL_TAX_COLLECTION_METHOD",
    "UK_COUNCIL_TAX_COLLECTION_STATUSES",
    "UK_COUNCIL_TAX_NATIONS",
    "UK_COUNCIL_TAX_PUBLISHED_MEASURES",
    "WALES",
    "WITHIN",
    "CollectionCheckThresholds",
    "CouncilTaxCollectionCheck",
    "PublishedCouncilTaxMeasure",
    "collection_status",
    "council_tax_collection_gate",
    "fold_gap",
    "load_published_council_tax_totals",
    "published_totals_from_rows",
    "published_totals_table",
    "uk_council_tax_collection_check",
    "with_council_tax_after_reduction",
]

UK_COUNCIL_TAX_COLLECTION_CHECK = "uk_council_tax_collection"
UK_COUNCIL_TAX_COLLECTION_METHOD = "uk-council-tax-collection-check-v1"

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
#: or its registered measure has no published rows for the year compared.
NO_PUBLISHED_MEASURE = "no published measure"
NO_PUBLISHED_ROWS_FOR_YEAR = "no published rows for the year compared"

_STAGE = "The council tax collection check"
_NATION_COLUMNS: tuple[str, ...] = (
    "nation",
    "basis",
    "measure",
    "year",
    "authorities",
    "authorities_matched",
    "modelled_total",
    "published_total",
    "matched_modelled_total",
    "matched_published_total",
    "matched_ratio",
    *UK_COUNCIL_TAX_COLLECTION_STATUSES,
    "below_floor",
)
_LOCAL_AUTHORITY_LEVEL = "local_authority"
_FISCAL_YEAR = "fiscal_year"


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
    and stay in the run directory; ``summary`` is what a report carries, with
    the disclosure floor applied when the source-household count ran.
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

    frame = (
        table.copy() if isinstance(table, pd.DataFrame) else pd.DataFrame(list(table))
    )
    missing = [column for column in PUBLISHED_TOTALS_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"The published totals carry no {missing}.")
    register = _measure_register(measures)
    for column in ("authority_code", "measure", "source"):
        values = frame[column].astype("string").str.strip()
        if values.isna().any() or values.eq("").any():
            raise ValueError(f"Every published total needs a nonblank {column}.")
        frame[column] = values
    bad_codes = sorted(
        {code for code in frame["authority_code"] if not _is_billing_authority(code)}
    )
    if bad_codes:
        raise ValueError(
            "Published totals name codes that are not Great Britain billing "
            f"authorities' GSS codes ({', '.join(UK_BILLING_AUTHORITY_PREFIXES)}): "
            f"{bad_codes}."
        )
    unknown = sorted(set(frame["measure"]) - set(register))
    if unknown:
        raise ValueError(
            f"Published totals carry measures with no registered basis: {unknown}."
        )
    misplaced = sorted(
        f"{code} ({measure})"
        for code, measure in zip(frame["authority_code"], frame["measure"], strict=True)
        if _nation(code) != register[measure].nation
    )
    if misplaced:
        raise ValueError(
            f"Published totals place authorities in another nation than their "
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
        raise ValueError(
            f"Published totals that are not finite and nonnegative: {named}."
        )
    frame["value"] = values
    # Chronicle may encode a year as digits. Check before casting so that
    # neither a Boolean nor a fractional period becomes a different year.
    if not all(
        _is_integer_year(year) or (isinstance(year, str) and year.isdecimal())
        for year in frame["year"]
    ):
        raise ValueError("Every published total needs an integer year.")
    frame["year"] = frame["year"].astype("int64")
    keys = ["authority_code", "measure", "year"]
    repeated = frame.loc[frame.duplicated(keys, keep=False), keys]
    if len(repeated):
        named = sorted(
            {
                f"{row.authority_code} ({row.measure}, {row.year})"
                for row in repeated.itertuples()
            }
        )
        raise ValueError(
            f"Published totals repeat an authority, measure and year: {named}."
        )
    ordered = [*PUBLISHED_TOTALS_COLUMNS] + [
        column for column in frame.columns if column not in PUBLISHED_TOTALS_COLUMNS
    ]
    return frame.loc[:, ordered].sort_values(keys, kind="stable").reset_index(drop=True)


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
    if expected_sha256 is not None:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"{path.name}: sha256 {digest} is not {expected_sha256}.")
    concepts = frozenset(_measure_register(measures))
    suffix = path.suffix.lower()
    if suffix == ".csv":
        table = pd.read_csv(
            path, dtype={"authority_code": str, "measure": str, "source": str}
        )
        table = published_totals_table(table, measures=measures)
        if table.empty:
            raise ValueError(f"{path.name} holds no published total.")
        return table
    facts: Iterable[Mapping[str, Any]]
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("kind") != VENDORED_RESOURCE_KIND:
            raise ValueError(f"{path.name} is not a vendored Chronicle facts resource.")
        if payload.get("row_count") != len(payload.get("rows", ())):
            raise ValueError(f"{path.name}: row_count disagrees with the rows carried.")
        verify_vendored_resource_feed_identity(payload, pin=pin)
        facts = payload["rows"]
    elif suffix == ".jsonl":
        facts = _consumer_facts(path, concepts)
    else:
        raise ValueError(f"{path.name}: read a .json, .jsonl or .csv file.")
    try:
        return published_totals_from_rows(facts, measures=measures)
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error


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
    out = household.copy()
    out[out_column] = np.maximum(bill - rebate, 0.0)
    return out


def _amounts(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame:
        raise ValueError(f"The household table carries no {column!r}.")
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{column!r} must be finite and nonnegative on every row.")
    return values


def _year_selection(
    published: pd.DataFrame,
    register: Mapping[str, PublishedCouncilTaxMeasure],
    years: int | Mapping[str, int] | None,
) -> pd.DataFrame:
    """Each measure's rows at one year, or refuse an ambiguous choice."""

    if isinstance(years, Mapping):
        unknown = sorted(set(years) - set(UK_COUNCIL_TAX_NATIONS))
        if unknown:
            raise ValueError(
                f"years names nations that levy no council tax: {unknown}."
            )
        chosen = list(years.values())
    else:
        chosen = [] if years is None else [years]
    for year in chosen:
        if not _is_integer_year(year):
            raise ValueError(
                f"years must name each fiscal year by its opening year as an "
                f"integer, not {year!r}."
            )
    kept = []
    for concept, rows in published.groupby("measure", sort=True):
        nation = register[str(concept)].nation
        year = years.get(nation) if isinstance(years, Mapping) else years
        if year is not None:
            rows = rows.loc[rows["year"] == int(year)]
        present = sorted(set(rows["year"].tolist()))
        if len(present) > 1:
            raise ValueError(
                f"{concept} is published for several years {present}; choose one "
                f"for {nation} with years."
            )
        kept.append(rows)
    if not kept:
        return published.iloc[0:0]
    return pd.concat(kept, ignore_index=True)


def _recode(
    codes: pd.Series, changes: Mapping[str, str], side: str, applied: list[dict]
) -> pd.Series:
    present = sorted(set(pd.unique(codes)) & set(changes))
    applied.extend({"from": old, "to": changes[old], "side": side} for old in present)
    if not present:
        return codes
    return codes.replace({old: changes[old] for old in present})


def _refuse_published_clashes(
    published: pd.DataFrame, changes: Mapping[str, str]
) -> None:
    """Refuse a code change onto a code the same measure and year already has.

    Two old codes merging into a new one are summed; an old code mapped onto a
    code printed beside it would count one authority twice.
    """

    clashes = []
    for (concept, year), rows in published.groupby(["measure", "year"], sort=True):
        present = set(rows["authority_code"])
        clashes.extend(
            f"{old} -> {changes[old]} ({concept}, {year})"
            for old in sorted(present & set(changes))
            if changes[old] in present
        )
    if clashes:
        raise ValueError(
            f"Published totals print both codes of a code change: {clashes}."
        )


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
    year: int,
    modelled_total: float | None,
    published_total: float | None,
    sources_count: int | None,
    recoded_from: str,
    thresholds: CollectionCheckThresholds,
) -> dict[str, Any]:
    """One authority's totals, ratio, fold gap and status.

    ``modelled_total`` is None when no household row carries the authority,
    ``published_total`` when no published row does; each is then listed, as
    NaN, not read as zero. ``sources_count`` is None when no count ran; an
    authority is below the floor when one or two source households carry it,
    the receipts' rule for a withheld figure.
    """

    ratio = gap = math.nan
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
    return {
        "authority_code": code,
        "nation": nation,
        "basis": basis,
        "measure": measure.concept,
        "year": year,
        "recoded_from": recoded_from,
        "has_households": modelled_total is not None,
        "has_published": published_total is not None,
        "modelled_total": (
            math.nan if modelled_total is None else float(modelled_total)
        ),
        "published_total": (
            math.nan if published_total is None else float(published_total)
        ),
        "ratio": ratio,
        "fold_gap": gap,
        "status": status,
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
    years: int | Mapping[str, int] | None = None,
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
    (:func:`load_published_council_tax_totals`). ``years`` picks the year
    compared: one for every measure, one per nation, or ``None`` to require
    that each measure is published for one year only.

    ``count_source_households`` counts each authority's distinct source
    households; by default it does so when the table carries
    ``household_id`` and ``source_household_id``. The count is the summary's
    disclosure check: without it the summary records that none ran and that
    it stays in the run directory.

    ``authorities`` and ``nations`` carry every figure and stay in the run
    directory; ``summary`` applies the floor (see the module docstring).
    """

    thresholds = thresholds or CollectionCheckThresholds()
    register = _measure_register(measures)
    changes = _code_changes(code_changes)
    published = published_totals_table(published, measures=measures)
    published = _year_selection(published, register, years)
    applied: list[dict[str, str]] = []

    # Published side: recode, then sum any authorities a change merges.
    _refuse_published_clashes(published, changes)
    published = published.assign(
        authority_code=_recode(
            published["authority_code"], changes, "published", applied
        )
    )
    published_values: dict[tuple[str, str], float] = {}
    published_sources: dict[str, list[str]] = {}
    published_year: dict[str, int] = {}
    for (code, concept), rows in published.groupby(
        ["authority_code", "measure"], sort=True
    ):
        published_values[(str(code), str(concept))] = math.fsum(rows["value"])
        published_sources.setdefault(str(concept), []).extend(rows["source"])
        published_year[str(concept)] = int(rows["year"].iloc[0])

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
            published_codes = {
                code for code, concept in published_values if concept == measure.concept
            }
            if not published_codes:
                not_compared.append(
                    {
                        "nation": nation,
                        "basis": basis,
                        "measure": measure.concept,
                        "reason": NO_PUBLISHED_ROWS_FOR_YEAR,
                    }
                )
                continue
            year = published_year[measure.concept]
            sources = sorted(set(published_sources[measure.concept]))
            rows_here = [
                _authority_row(
                    code,
                    nation=nation,
                    basis=basis,
                    measure=measure,
                    year=year,
                    modelled_total=authority_totals[basis].get(code),
                    published_total=published_values.get((code, measure.concept)),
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
                published.loc[published["measure"] == measure.concept, "value"]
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
                    "year": year,
                    "authorities": len(rows_here),
                    "authorities_matched": len(matched),
                    "modelled_total": modelled_nation,
                    "published_total": published_nation,
                    "matched_modelled_total": matched_m,
                    "matched_published_total": matched_p,
                    "matched_ratio": matched_ratio,
                    **all_counts,
                    "below_floor": len(below_floor) if count else None,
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
                    "year": year,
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
                }
            )

    authorities = pd.DataFrame(
        authority_rows,
        columns=[
            "authority_code",
            "nation",
            "basis",
            "measure",
            "year",
            "recoded_from",
            "has_households",
            "has_published",
            "modelled_total",
            "published_total",
            "ratio",
            "fold_gap",
            "status",
            "source_households",
            "support_below_floor",
        ],
    )
    # Typed even when empty, so an empty table reads like a full one.
    authorities = authorities.astype(
        {
            "year": "int64",
            "has_households": bool,
            "has_published": bool,
            "modelled_total": float,
            "published_total": float,
            "ratio": float,
            "fold_gap": float,
            "source_households": "Int64",
            "support_below_floor": "boolean",
        }
    )
    nations = pd.DataFrame(nation_rows, columns=list(_NATION_COLUMNS)).astype(
        {
            "year": "int64",
            "authorities": "int64",
            "authorities_matched": "int64",
            "modelled_total": float,
            "published_total": float,
            "matched_modelled_total": float,
            "matched_published_total": float,
            "matched_ratio": float,
            **{status: "int64" for status in UK_COUNCIL_TAX_COLLECTION_STATUSES},
            "below_floor": "Int64",
        }
    )
    summary = {
        "check": UK_COUNCIL_TAX_COLLECTION_CHECK,
        "method": UK_COUNCIL_TAX_COLLECTION_METHOD,
        "thresholds": thresholds.as_dict(),
        "disclosure_checked": bool(count),
        "disclosure_floor_source_households": UK_DISCLOSURE_FLOOR if count else None,
        "withheld": UK_WITHHELD if count else None,
        # Without the source-household count nothing here has been checked
        # against the floor, so the summary stays local like the tables.
        "summary_scope": "report" if count else "run directory only",
        "per_authority_table": "run directory only",
        "nation_table": "run directory only",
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
    when a registered measure has no published rows for the year compared
    (a wrong file, year or vendoring selection would otherwise pass with no
    evidence); and for a compared nation and basis, when the share of its
    matched authorities that are flagged exceeds ``maximum_flagged_share``,
    when no authority is matched, or, unless ``allow_unmatched``, when any
    authority is published only, modelled only or published at zero.

    The gate reads the summary's counts and lists, which leave out a
    below-floor authority, so a status the summary withholds never moves the
    gate. Without a disclosure check the gate stays in the run directory.
    It omits codes and withholds the matched ratio.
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
            "the year compared."
        )
    for entry in entries:
        label = (
            f"{entry['nation']} {entry['basis']} ({entry['measure']}, {entry['year']})"
        )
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
                "year": entry["year"],
                "counts": dict(entry["counts"]),
                "below_floor": None if below_floor is None else len(below_floor),
                "flagged_share": share,
                "matched_ratio": entry.get("matched_ratio") if named else UK_WITHHELD,
            }
        )
    not_compared = [dict(item) for item in summary.get("not_compared", ())]
    missing = sorted(
        f"{item['nation']} {item['basis']} ({item.get('measure')})"
        for item in not_compared
        if item.get("reason") == NO_PUBLISHED_ROWS_FOR_YEAR
    )
    if missing and not allow_uncompared_measures:
        failures.append(
            f"Registered measures with {NO_PUBLISHED_ROWS_FOR_YEAR}: {missing}."
        )
    return GateResult(
        name=UK_COUNCIL_TAX_COLLECTION_CHECK,
        passed=not failures,
        failures=tuple(failures),
        details={
            "thresholds": dict(summary.get("thresholds") or {}),
            "maximum_flagged_share": float(maximum_flagged_share),
            "allow_unmatched": bool(allow_unmatched),
            "allow_uncompared_measures": bool(allow_uncompared_measures),
            "disclosure_checked": named,
            "summary_scope": summary.get("summary_scope", "run directory only"),
            "comparisons": comparisons,
            "not_compared": not_compared,
            "recodes": [dict(item) for item in summary.get("recodes", ())]
            if named
            else [],
        },
    )
