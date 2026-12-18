"""The national level of land under homes, by each route on one basis (D5).

PolicyEngine/uk-land-value-tax#20 leaves open which route sets the £ level of
land under homes in England and Wales (scoping D5), and the stock cell note
(microcosm#1524) records that today's comparison with ONS mixes dates and
coverage. This module sets the routes side by side on one stated stock date
and price basis, from explicit inputs only:

- **(a) the buildings route:** the stock table's land, the homes' value less
  their depreciated rebuilding cost, under any of its variants;
- **(b) the consistent-ratio route:** the stock table's value × ONS's land
  under dwellings ÷ (that land + ONS's dwellings), both on the comparison's
  basis, applied after the residual as one stated factor;
- **ONS's land under dwellings** carried to England and Wales by its stated
  split;
- **(c) the household sector:** owner-occupied land plus household
  landlords' share of the privately rented land, against ONS's households
  sector (its land under dwellings where given, E44N as an upper bound, and
  its dwellings plus E44N against the same homes' value), and against a
  caller's lower reference where given (:class:`LowerReference`).

Every input states its geography, stock date, price year, edition and the
split that carries a UK figure to England and Wales (:class:`Basis`). A
price index moves values between price years. Anything missing, or anything
the index cannot reconcile, is refused (:class:`ComparisonRefusedError`) unless
the caller passes an :class:`Adjustment` for that input and field, which the
result records. An adjustment that answers no gap is refused too.

The checks come back as data (:class:`Flag`), not prose: mixed vintages,
differing UK splits, absent landlord coverage, land counted twice by
overlapping ledger blocks (household land plus corporate land holding the
same homes), ratios outside a tolerance the caller gives, upper bounds the
household sector exceeds and a lower reference it falls below, a household
check that ran on ceilings only, and the stock cells that route (b)'s factor
puts above their value or above the land overlay's cap on a home's land
share. :func:`check_ledger` runs the same basis rules and the double-count
check on any set of ledger blocks, all from the one edition it is given.

Every included ledger block and every comparator must come from the ONS
edition (and, in :func:`compare_land_levels`, state the accounts' reference
date) whatever its ``series``; a block from another source, such as the
stock table or a build, comes in only by a recorded edition adjustment.

The module reads no feed or survey file, and the caller passes every
figure. :func:`stock_table_land_from_cells` sums the stock cell blocks'
central land and value by tenure, keeps each cell's land share and homes,
and reads the stock date and price year from the resources the blocks were
loaded from (by default the committed ones), so no caller label sets them.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from importlib import resources as importlib_resources
from itertools import combinations

from microcosm.build.uk_runtime.float_tolerance import UK_FLOAT_RELATIVE_TOLERANCE
from microcosm.build.uk_runtime.household_land_overlay import DEFAULT_LAND_CAP_SHARE
from microcosm.build.uk_runtime.stock_cells import (
    STOCK_CELL_RESOURCES,
    StockCellStructure,
    StockCellValues,
    resource_digest,
)

__all__ = [
    "Adjustment",
    "Basis",
    "ComparisonBasis",
    "ComparisonRefusedError",
    "ENGLAND_AND_WALES",
    "FIELDS",
    "FLAG_CODES",
    "Figure",
    "Flag",
    "HOUSEHOLDS",
    "HOUSEHOLD_BLOCK",
    "InputRecord",
    "LandBlock",
    "LandLevelComparison",
    "LandlordCoverage",
    "LedgerCheck",
    "LowerReference",
    "NATIVE_SPLIT_BASIS",
    "PRICE_INDEX",
    "PriceIndex",
    "SEGMENTS",
    "STOCK_TABLE",
    "SectorAccounts",
    "StockCells",
    "StockTableLand",
    "TENURES",
    "TOTAL_ECONOMY",
    "UNITED_KINGDOM",
    "UkSplit",
    "check_ledger",
    "compare_land_levels",
    "overlapping_blocks",
    "restate_prices",
    "stock_table_land_from_cells",
]

ENGLAND_AND_WALES = "england_and_wales"
UNITED_KINGDOM = "united_kingdom"
_GEOGRAPHIES = frozenset({ENGLAND_AND_WALES, UNITED_KINGDOM})
NATIVE_SPLIT_BASIS = "native: the figure covers England and Wales"
#: The fields every input states, in the order they are checked.
FIELDS = ("geography", "uk_split", "stock_date", "price_year", "edition")
TENURES = ("owner_occupied", "privately_rented", "social")
#: The input name of the stock table, for an :class:`Adjustment`.
STOCK_TABLE = "stock_table"
#: Input name for accepting an index from another area as a proxy.
PRICE_INDEX = "price_index"
#: ONS's sector codes the routes read: the total economy and households.
TOTAL_ECONOMY = "S.1"
HOUSEHOLDS = "S.14"
#: The name of the household sector's block in a comparison's ledger.
HOUSEHOLD_BLOCK = "household_sector_land"
_LET_HOMES = frozenset({"household_let_homes", "company_let_homes"})
#: What a ledger block can hold. Two included blocks that share one are
#: counting the same land twice.
SEGMENTS = frozenset(
    {
        "owner_occupied_homes",
        *_LET_HOMES,
        "non_resident_owned_homes",
        "housing_association_homes",
        "public_corporation_homes",
        "household_other_land",
        "corporate_other_land",
        "government_land",
        "npish_land",
        "financial_corporation_land",
    }
)
FLAG_CODES = (
    "mixed_vintages",
    "uk_splits_differ",
    "landlord_coverage_absent",
    "household_comparison_missing",
    "land_counted_twice",
    "ratio_undefined",
    "ratio_outside_tolerance",
    "above_upper_bound",
    "below_lower_bound",
    "household_check_one_sided",
    "rescaled_land_above_value",
    "rescaled_cell_land_above_value",
    "rescaled_cell_land_above_cap",
    "route_b_cells_unchecked",
)


class ComparisonRefusedError(ValueError):
    """An input's field is missing or does not match the comparison's basis."""

    def __init__(self, input_name: str, field_name: str, problem: str) -> None:
        self.input_name = input_name
        self.field_name = field_name
        self.problem = problem
        super().__init__(
            f"{input_name}: {field_name} {problem}. Pass an Adjustment for "
            f"({input_name!r}, {field_name!r}) to compare it anyway."
        )


@dataclass(frozen=True)
class UkSplit:
    """The share of a UK figure that falls in England and Wales, and how it
    is measured (for example, England and Wales's dwellings over the UK's)."""

    share: float
    basis: str

    @classmethod
    def native(cls) -> UkSplit:
        """The split of a figure that already covers England and Wales."""
        return cls(1.0, NATIVE_SPLIT_BASIS)


@dataclass(frozen=True)
class Basis:
    """What a figure covers and when.

    ``stock_date`` is the ISO date the stock is measured at (end-2024 is
    ``"2024-12-31"``). ``price_year`` is the key of the price index the
    values are in: a year for its mean (``"2024"``) or a month
    (``"2024-12"``). ``edition`` names the publication or build.
    """

    geography: str
    stock_date: str
    price_year: str
    edition: str
    uk_split: UkSplit | None


@dataclass(frozen=True)
class Figure:
    """One £ figure, such as an ONS series in one sector.

    ``series`` labels the figure (an ONS series code, say) for the record;
    no check reads it. Which edition a figure must come from depends on
    where it enters the comparison, not on its series.
    """

    name: str
    gbp: float
    basis: Basis
    series: str = ""


@dataclass(frozen=True)
class StockCells:
    """The stock table's cells, so route (b)'s factor is checked cell by cell.

    ``names`` name the cells (``"<MSOA>:<band>"`` for a cell's private homes,
    ``"social:<authority>"`` for an authority's social homes). ``land_share``
    is each cell's land per home over its value per home, ``value_per_home``
    its value per home in the stock table's prices, and ``homes`` maps each
    tenure to each cell's homes. The cells must be the stock table's own:
    their homes × value per home sum to its value by tenure, and × land
    share to its land. Restating the stock table in other prices scales
    ``value_per_home`` with it.
    """

    names: tuple[str, ...]
    land_share: tuple[float, ...]
    value_per_home: tuple[float, ...]
    homes: Mapping[str, tuple[float, ...]]


@dataclass(frozen=True)
class StockTableLand:
    """The stock table's land and value in England and Wales by tenure,
    under one variant (``"central"``, ``"target_b"``, ``"kappa_1"`` …).

    ``cells``, where the variant has them, lets the comparison check route
    (b)'s factor in each cell; without them it checks the tenure totals only
    and says so.
    """

    variant: str
    land: Mapping[str, float]
    value: Mapping[str, float]
    basis: Basis
    cells: StockCells | None = None


@dataclass(frozen=True)
class SectorAccounts:
    """ONS's sector accounts from one balance sheet edition.

    ``land_under_dwellings`` and ``dwellings`` (AN.111) map ONS sector codes
    to figures and must hold the total economy (``"S.1"``); the households
    sector (``"S.14"``) feeds the household check where given.
    ``household_land`` is the households sector's land of every kind (E44N).
    Every figure must come from ``edition`` and state ``reference_date`` as
    its stock date unless adjusted.
    """

    edition: str
    reference_date: str
    land_under_dwellings: Mapping[str, Figure]
    dwellings: Mapping[str, Figure]
    household_land: Figure | None = None

    def figures(self) -> tuple[Figure, ...]:
        out = [*self.land_under_dwellings.values(), *self.dwellings.values()]
        if self.household_land is not None:
            out.append(self.household_land)
        return tuple(out)


@dataclass(frozen=True)
class PriceIndex:
    """A price index that moves values between price years."""

    name: str
    edition: str
    geography: str
    levels: Mapping[str, float]

    def carry(self, source: str, target: str) -> float:
        """The factor that moves a value in ``source`` prices to ``target``."""
        if _blank(source) or _blank(target):
            raise ValueError("The source and target price years must be stated.")
        if self.geography not in _GEOGRAPHIES:
            raise ValueError("The price index must cover England and Wales or the UK.")
        return float(self.levels[target]) / float(self.levels[source])


@dataclass(frozen=True)
class ComparisonBasis:
    """The one stock date and price year every figure is set on. The
    geography is always England and Wales. ``stock_edition``, when given,
    pins the stock table build the comparison must read."""

    stock_date: str
    price_year: str
    geography: str = ENGLAND_AND_WALES
    stock_edition: str | None = None


@dataclass(frozen=True)
class Adjustment:
    """A recorded answer to one gap in one input's basis.

    For ``geography`` and ``uk_split`` the factor carries the figure to
    England and Wales in place of a split; for ``price_year`` it replaces the
    index's carry; for ``stock_date`` and ``edition`` it multiplies the
    figure (1.0 accepts it as it is). ``reason`` says why.
    """

    input: str
    field: str
    factor: float
    reason: str


@dataclass(frozen=True)
class LandlordCoverage:
    """The share of privately rented land and value the households sector
    holds, and which homes that covers.

    A share read off the build's ``buy_to_let_property_value`` holds two
    price bases and is valid at the dataset's own year only: see "Landlord
    coverage" in ``docs/uk-land-level-comparison-1521.md`` (microcosm#2161).
    """

    share: float
    basis: str
    covers: frozenset[str] = frozenset({"household_let_homes"})

    @property
    def effective_covers(self) -> frozenset[str]:
        """Rental segments included by the share used in the calculation."""
        share = float(self.share)
        if share == 0:
            return frozenset()
        if share == 1:
            return self.covers | _LET_HOMES
        return self.covers


@dataclass(frozen=True)
class LowerReference:
    """A floor for the household sector's land under homes.

    Until ONS gives households' land under dwellings (``S.14``), the
    household check has ceilings only. A lower reference, such as E44N less
    households' land other than under dwellings (mostly farmland), lets it
    catch a route whose land is too low. ``provenance`` says how the figure
    was put together and from which sources.
    """

    figure: Figure
    provenance: str


@dataclass(frozen=True)
class LandBlock:
    """One row of a land ledger: a figure, the segments of land it holds and
    whether the total includes it."""

    figure: Figure
    covers: frozenset[str]
    included: bool = True

    @property
    def name(self) -> str:
        return self.figure.name


@dataclass(frozen=True)
class Flag:
    """A check's finding, as data."""

    code: str
    subject: str
    detail: Mapping[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"code": self.code, "subject": self.subject, "detail": self.detail}


@dataclass(frozen=True)
class InputRecord:
    """How one input reached the comparison's basis."""

    name: str
    series: str
    basis: Basis
    split: float
    split_basis: str
    price_carry: float
    adjustment: float
    adjusted_fields: tuple[str, ...]

    @property
    def factor(self) -> float:
        return self.split * self.price_carry * self.adjustment

    def to_dict(self) -> dict:
        return {**asdict(self), "factor": self.factor}


@dataclass(frozen=True)
class LedgerCheck:
    """The included blocks' total on one basis, beside an optional
    comparator."""

    parts: Mapping[str, float]
    total: float
    comparator: float | None
    ratio: float | None
    inputs: tuple[InputRecord, ...]
    adjustments: tuple[Adjustment, ...]
    flags: tuple[Flag, ...]

    def flag_codes(self) -> frozenset[str]:
        return frozenset(flag.code for flag in self.flags)


@dataclass(frozen=True)
class LandLevelComparison:
    """The routes on one basis, with every input's record and the flags."""

    basis: Mapping[str, object]
    inputs: tuple[InputRecord, ...]
    adjustments: tuple[Adjustment, ...]
    routes: Mapping[str, float | None]
    by_tenure: Mapping[str, Mapping[str, float]]
    household: Mapping[str, float | None]
    ledger: Mapping[str, object] | None
    ratios: Mapping[str, float]
    flags: tuple[Flag, ...]

    def flag_codes(self) -> frozenset[str]:
        return frozenset(flag.code for flag in self.flags)

    def to_dict(self) -> dict:
        return {
            "basis": dict(self.basis),
            "inputs": [record.to_dict() for record in self.inputs],
            "adjustments": [asdict(adjustment) for adjustment in self.adjustments],
            "routes": dict(self.routes),
            "by_tenure": {name: dict(row) for name, row in self.by_tenure.items()},
            "household": dict(self.household),
            "ledger": None if self.ledger is None else dict(self.ledger),
            "ratios": dict(self.ratios),
            "flags": [flag.to_dict() for flag in self.flags],
        }


# ----------------------------------------------------------------------------
# Checks on the inputs


def _finite(value: float, what: str, *, positive: bool = False) -> float:
    out = float(value)
    if not math.isfinite(out) or out < 0 or (positive and out == 0):
        sign = "positive" if positive else "nonnegative"
        raise ValueError(f"{what} must be a finite {sign} number, not {value!r}.")
    return out


def _blank(text: object) -> bool:
    """Whether stated text is missing: empty, whitespace or not text."""
    return not isinstance(text, str) or not text.strip()


def _is_iso_date(text: str) -> bool:
    try:
        _dt.date.fromisoformat(text)
    except (TypeError, ValueError):
        return False
    return True


def _check_target(target: ComparisonBasis, index: PriceIndex) -> None:
    if target.geography != ENGLAND_AND_WALES:
        raise ValueError("The comparison is set in England and Wales.")
    if not _is_iso_date(target.stock_date):
        raise ValueError("The comparison's stock date must be an ISO date.")
    if _blank(index.name) or _blank(index.edition) or _blank(index.geography):
        raise ValueError("The price index must state its name, edition and area.")
    if _blank(target.price_year):
        raise ValueError("The comparison must state its target price year.")
    if not index.levels:
        raise ValueError("The price index has no levels.")
    for key, level in index.levels.items():
        _finite(level, f"{index.name} at {key}", positive=True)
    if target.price_year not in index.levels:
        raise ValueError(
            f"The comparison's price year {target.price_year!r} is not in {index.name}."
        )


def _check_segments(covers: Iterable[str], what: str) -> frozenset[str]:
    out = frozenset(covers)
    if not out:
        raise ValueError(f"{what} covers no segment of land.")
    unknown = out - SEGMENTS
    if unknown:
        raise ValueError(f"{what} covers undeclared segments {sorted(unknown)}.")
    return out


def _check_cells(cells: StockCells, stock: StockTableLand) -> None:
    count = len(cells.names)
    if not count:
        raise ValueError("The stock table's cells hold no cell.")
    if any(_blank(name) for name in cells.names) or len(set(cells.names)) != count:
        raise ValueError("Each stock cell needs its own nonblank name.")
    for what, column in (
        ("land shares", cells.land_share),
        ("values per home", cells.value_per_home),
    ):
        if len(column) != count:
            raise ValueError(f"The stock cells' {what} do not align with their names.")
    for share in cells.land_share:
        _finite(share, "A stock cell's land share")
    for worth in cells.value_per_home:
        _finite(worth, "A stock cell's value per home")
    if tuple(sorted(cells.homes)) != tuple(sorted(TENURES)):
        raise ValueError(
            f"The stock cells' homes must hold exactly {', '.join(TENURES)}."
        )
    for tenure in TENURES:
        if len(cells.homes[tenure]) != count:
            raise ValueError(
                f"The stock cells' {tenure} homes do not align with their names."
            )
        for homes in cells.homes[tenure]:
            _finite(homes, f"A stock cell's {tenure} homes")
    for tenure in TENURES:
        homes = cells.homes[tenure]
        sums = {
            "value": math.fsum(
                h * v for h, v in zip(homes, cells.value_per_home, strict=True)
            ),
            "land": math.fsum(
                h * a * v
                for h, a, v in zip(
                    homes, cells.land_share, cells.value_per_home, strict=True
                )
            ),
        }
        for what, total in sums.items():
            table = stock.value if what == "value" else stock.land
            if not math.isclose(total, table[tenure], rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(
                    f"The stock cells do not sum to the stock table's {tenure} {what}."
                )


def _check_cap(land_cap_share: float) -> float:
    if isinstance(land_cap_share, bool) or not isinstance(land_cap_share, (int, float)):
        raise ValueError("The land cap share must be a number in (0, 1].")
    cap = float(land_cap_share)
    if not (math.isfinite(cap) and 0.0 < cap <= 1.0):
        raise ValueError("The land cap share must lie in (0, 1].")
    return cap


def _check_lower_reference(reference: LowerReference | None) -> None:
    if reference is None:
        return
    if _blank(reference.provenance):
        raise ValueError("The lower reference must state its provenance.")
    _finite(reference.figure.gbp, reference.figure.name, positive=True)


def _check_stock(stock: StockTableLand) -> None:
    if _blank(stock.variant):
        raise ValueError("The stock table's land must name its variant.")
    for what, table in (("land", stock.land), ("value", stock.value)):
        if tuple(sorted(table)) != tuple(sorted(TENURES)):
            raise ValueError(
                f"The stock table's {what} must hold exactly {', '.join(TENURES)}."
            )
        for tenure in TENURES:
            _finite(table[tenure], f"The stock table's {what}, {tenure}")
    for tenure in TENURES:
        if stock.land[tenure] > stock.value[tenure]:
            raise ValueError(f"The stock table's {tenure} land exceeds its value.")
    if stock.cells is not None:
        _check_cells(stock.cells, stock)


def _check_accounts(accounts: SectorAccounts) -> None:
    if _blank(accounts.edition):
        raise ValueError("The sector accounts must name their edition.")
    if not _is_iso_date(accounts.reference_date):
        raise ValueError("The sector accounts' reference date must be an ISO date.")
    for what, table in (
        ("land under dwellings", accounts.land_under_dwellings),
        ("dwellings", accounts.dwellings),
    ):
        if TOTAL_ECONOMY not in table:
            raise ValueError(
                f"The sector accounts' {what} must hold the total economy "
                f"({TOTAL_ECONOMY})."
            )
    for figure in accounts.figures():
        _finite(figure.gbp, figure.name)


def _check_tolerance(tolerance: float) -> float:
    return _finite(tolerance, "The tolerance")


def _check_coverage(coverage: LandlordCoverage | None) -> None:
    if coverage is None:
        return
    share = float(coverage.share)
    if not (math.isfinite(share) and 0.0 <= share <= 1.0):
        raise ValueError("The landlord coverage share must lie in [0, 1].")
    if _blank(coverage.basis):
        raise ValueError("The landlord coverage must state its basis.")
    _check_segments(coverage.covers, "The landlord coverage")


# ----------------------------------------------------------------------------
# Bringing inputs to one basis


def _split_problem(geography: str, split: UkSplit | None) -> str | None:
    if split is None:
        return "is missing"
    share = float(split.share)
    if not (math.isfinite(share) and 0.0 < share <= 1.0):
        return f"share {split.share!r} lies outside (0, 1]"
    if _blank(split.basis):
        return "states no basis"
    if geography == ENGLAND_AND_WALES and share != 1.0:
        return f"is {share} on a figure that already covers England and Wales"
    if geography == UNITED_KINGDOM and share == 1.0:
        return (
            "is 1 on a UK figure, which would count Scotland's and Northern "
            "Ireland's land"
        )
    return None


class _Mover:
    """Brings inputs to the comparison's basis and records what it did."""

    def __init__(
        self,
        target: ComparisonBasis,
        index: PriceIndex,
        adjustments: Sequence[Adjustment],
    ) -> None:
        self.target = target
        self.index = index
        self.adjustments: dict[tuple[str, str], Adjustment] = {}
        for adjustment in adjustments:
            if adjustment.field not in FIELDS:
                raise ValueError(
                    f"An adjustment names the field {adjustment.field!r}; the "
                    f"fields are {', '.join(FIELDS)}."
                )
            if _blank(adjustment.reason):
                raise ValueError(
                    f"The adjustment for ({adjustment.input!r}, "
                    f"{adjustment.field!r}) states no reason."
                )
            _finite(adjustment.factor, "An adjustment's factor", positive=True)
            key = (adjustment.input, adjustment.field)
            if key in self.adjustments:
                raise ValueError(f"Two adjustments answer {key}.")
            self.adjustments[key] = adjustment
        self.used: set[tuple[str, str]] = set()
        if index.geography not in _GEOGRAPHIES:
            answer = self._gap(
                PRICE_INDEX, "geography", f"is {index.geography!r}, outside the UK"
            )
            if answer.factor != 1.0:
                raise ValueError("Accept a proxy price index with a factor of 1.")
            # An explicit proxy uses the same changes in prices. Keep the
            # supplied index's original geography in the comparison record.
            self.index = replace(index, geography=target.geography)
        self.records: list[InputRecord] = []
        self._base_year = target.price_year
        self.to_target = 1.0

    def amount(self, gbp: float, record: InputRecord) -> float:
        """Compare in the first input's prices, before the common target carry.

        Records describe the full move to the target. A manual price adjustment
        already gives that move, so back out the common carry in that case.
        """
        if "price_year" in record.adjusted_fields:
            return gbp * record.factor / self.to_target
        carry = self.index.carry(record.basis.price_year, self._base_year)
        return gbp * (record.split * carry * record.adjustment)

    def target_amounts(self, amounts: Mapping[str, float]) -> dict[str, float]:
        return {key: amount * self.to_target for key, amount in amounts.items()}

    def _gap(self, name: str, field_name: str, problem: str) -> Adjustment:
        adjustment = self.adjustments.get((name, field_name))
        if adjustment is None:
            raise ComparisonRefusedError(name, field_name, problem)
        self.used.add((name, field_name))
        return adjustment

    def bring(
        self,
        name: str,
        basis: Basis,
        *,
        series: str = "",
        edition: str | None = None,
        reference_date: str | None = None,
    ) -> InputRecord:
        """Check one input's basis. ``edition``, when given, is the edition
        the input must come from, and ``reference_date`` the stock date its
        source states (the sector accounts' reference date). A stock date
        that differs from the comparison's or the source's is one gap, which
        one adjustment answers."""
        if name == PRICE_INDEX or any(record.name == name for record in self.records):
            raise ValueError(f"Two inputs are named {name!r}.")
        adjusted: list[str] = []
        adjustment = 1.0

        if not basis.geography or basis.geography not in _GEOGRAPHIES:
            problem = (
                "is missing"
                if not basis.geography
                else f"is {basis.geography!r}, neither England and Wales nor the UK"
            )
            answer = self._gap(name, "geography", problem)
            adjusted.append("geography")
            split, split_basis = answer.factor, f"adjustment: {answer.reason}"
        else:
            problem = _split_problem(basis.geography, basis.uk_split)
            if problem is not None:
                answer = self._gap(name, "uk_split", problem)
                adjusted.append("uk_split")
                split, split_basis = answer.factor, f"adjustment: {answer.reason}"
            else:
                assert basis.uk_split is not None
                split, split_basis = float(basis.uk_split.share), basis.uk_split.basis

        problem = None
        if not _is_iso_date(basis.stock_date):
            problem = "is missing or not an ISO date"
        elif basis.stock_date != self.target.stock_date:
            problem = (
                f"is {basis.stock_date}, not the comparison's {self.target.stock_date}"
            )
        elif reference_date is not None and basis.stock_date != reference_date:
            problem = (
                f"is {basis.stock_date}, not the accounts' reference date "
                f"{reference_date}"
            )
        if problem is not None:
            adjustment *= self._gap(name, "stock_date", problem).factor
            adjusted.append("stock_date")

        if _blank(basis.price_year) or basis.price_year not in self.index.levels:
            problem = (
                "is missing"
                if _blank(basis.price_year)
                else f"{basis.price_year!r} is not in {self.index.name}"
            )
            price_carry = self._gap(name, "price_year", problem).factor
            adjusted.append("price_year")
        else:
            price_carry = self.index.carry(basis.price_year, self.target.price_year)
            if not self.records:
                self._base_year = basis.price_year
                self.to_target = price_carry

        problem = None
        if _blank(basis.edition):
            problem = "is missing"
        elif edition is not None and basis.edition != edition:
            problem = f"is {basis.edition!r}, not {edition!r}"
        if problem is not None:
            adjustment *= self._gap(name, "edition", problem).factor
            adjusted.append("edition")

        record = InputRecord(
            name=name,
            series=series,
            basis=basis,
            split=split,
            split_basis=split_basis,
            price_carry=price_carry,
            adjustment=adjustment,
            adjusted_fields=tuple(adjusted),
        )
        self.records.append(record)
        return record

    def finish(self) -> tuple[Adjustment, ...]:
        """Refuse any adjustment that answered no gap; return the used ones."""
        unused = sorted(set(self.adjustments) - self.used)
        if unused:
            raise ValueError(
                f"Adjustments {unused} answer no gap; drop them, so the record "
                "holds only the adjustments the comparison needed."
            )
        return tuple(
            adjustment
            for key, adjustment in self.adjustments.items()
            if key in self.used
        )


def restate_prices(figure: Figure, index: PriceIndex, price_year: str) -> Figure:
    """The same figure in another price year of the same index."""
    carry = index.carry(figure.basis.price_year, price_year)
    basis = Basis(
        geography=figure.basis.geography,
        stock_date=figure.basis.stock_date,
        price_year=price_year,
        edition=figure.basis.edition,
        uk_split=figure.basis.uk_split,
    )
    return Figure(figure.name, figure.gbp * carry, basis, figure.series)


# ----------------------------------------------------------------------------
# Flags


def _vintage_flag(records: Sequence[InputRecord]) -> Flag | None:
    mixed = [
        record
        for record in records
        if {"stock_date", "edition"} & set(record.adjusted_fields)
    ]
    if not mixed:
        return None
    return Flag(
        "mixed_vintages",
        ", ".join(record.name for record in mixed),
        {
            "stock_dates": {r.name: r.basis.stock_date for r in records},
            "editions": {r.name: r.basis.edition for r in records},
            "adjusted": {r.name: list(r.adjusted_fields) for r in mixed},
        },
    )


def _split_flag(records: Sequence[InputRecord]) -> Flag | None:
    splits = {
        record.name: (record.split, record.split_basis)
        for record in records
        if record.basis.geography == UNITED_KINGDOM
    }
    if len(set(splits.values())) <= 1:
        return None
    return Flag(
        "uk_splits_differ",
        ", ".join(sorted(splits)),
        {name: {"share": s, "basis": b} for name, (s, b) in sorted(splits.items())},
    )


def overlapping_blocks(
    blocks: Sequence[LandBlock],
) -> tuple[tuple[str, str, frozenset[str]], ...]:
    """Each pair of included blocks that hold a segment in common, with the
    segments they share."""
    included = [block for block in blocks if block.included]
    out = []
    for first, second in combinations(included, 2):
        shared = frozenset(first.covers) & frozenset(second.covers)
        if shared:
            out.append((first.name, second.name, shared))
    return tuple(out)


def _double_count_flags(blocks: Sequence[LandBlock]) -> list[Flag]:
    return [
        Flag(
            "land_counted_twice",
            f"{first} + {second}",
            {"blocks": [first, second], "segments": sorted(shared)},
        )
        for first, second, shared in overlapping_blocks(blocks)
    ]


def _ratio(
    name: str, numerator: float, denominator: float, flags: list[Flag]
) -> float | None:
    if denominator == 0:
        flags.append(Flag("ratio_undefined", name, {"denominator": denominator}))
        return None
    return numerator / denominator


def _above(amount: float, limit: float, *, abs_tol: float = 0.0) -> bool:
    """An inclusive limit allows the shared UK relative rounding tolerance."""
    return amount > limit and not math.isclose(
        amount, limit, rel_tol=UK_FLOAT_RELATIVE_TOLERANCE, abs_tol=abs_tol
    )


def _cell_flags(
    cells: StockCells | None,
    factor: float | None,
    ons_ratio: float,
    cap: float,
) -> list[Flag]:
    """Route (b) cell by cell: the cells its factor puts above their value
    and above the land overlay's cap on a home's land share.

    Route (b) multiplies each cell's land by ``factor``, so a cell's land
    share becomes ``factor`` × its share. When route (a) has no land at all
    (``factor`` is None), route (b) sets every cell's share to ONS's ratio.
    The detail names the cells, which are public data, and counts them and
    their homes by tenure.
    """

    if cells is None:
        return [
            Flag(
                "route_b_cells_unchecked",
                "route_b",
                {"checked": "tenure totals only", "missing": "the stock table's cells"},
            )
        ]
    if factor is None:
        shares = [ons_ratio] * len(cells.names)
    else:
        shares = [factor * float(share) for share in cells.land_share]
    flags = []
    for code, limit, bound in (
        ("rescaled_cell_land_above_value", 1.0, "the cell's value"),
        (
            "rescaled_cell_land_above_cap",
            cap,
            "the land overlay's cap on a home's land share (land_cap_share)",
        ),
    ):
        over = [i for i, share in enumerate(shares) if _above(share, limit)]
        if not over:
            continue
        homes = {t: math.fsum(float(cells.homes[t][i]) for i in over) for t in TENURES}
        flags.append(
            Flag(
                code,
                "route_b",
                {
                    "factor": factor,
                    "limit": limit,
                    "bound": bound,
                    "cells": len(over),
                    "homes": {**homes, "all": math.fsum(homes.values())},
                    "cell_names": sorted(cells.names[i] for i in over),
                },
            )
        )
    return flags


def _tolerance_flags(ratios: Mapping[str, float], tolerance: float) -> list[Flag]:
    # Subtracting one can lose precision at either endpoint. Allow rounding
    # at the scale of one for dimensionless deviations, never for amounts.
    return [
        Flag(
            "ratio_outside_tolerance",
            name,
            {"ratio": ratio, "tolerance": tolerance},
        )
        for name, ratio in ratios.items()
        if _above(abs(ratio - 1), tolerance, abs_tol=UK_FLOAT_RELATIVE_TOLERANCE)
    ]


# ----------------------------------------------------------------------------
# The ledger


def _check_blocks(blocks: Sequence[LandBlock]) -> None:
    names = [block.name for block in blocks]
    if len(set(names)) != len(names):
        raise ValueError("Two ledger blocks share a name.")
    for block in blocks:
        _check_segments(block.covers, f"Ledger block {block.name}")
        _finite(block.figure.gbp, f"Ledger block {block.name}")


def _bring_ledger(
    mover: _Mover,
    blocks: Sequence[LandBlock],
    comparator: Figure | None,
    *,
    edition: str,
    reference_date: str | None = None,
) -> tuple[dict[str, float], float | None]:
    """Each included block and the comparator in the same base prices. Every
    one must come from ``edition`` (and state ``reference_date``, when
    given) whatever its series; a block from another source needs a
    recorded edition adjustment."""
    parts: dict[str, float] = {}
    for block in blocks:
        if not block.included:
            continue
        figure = block.figure
        record = mover.bring(
            figure.name,
            figure.basis,
            series=figure.series,
            edition=edition,
            reference_date=reference_date,
        )
        parts[figure.name] = mover.amount(figure.gbp, record)
    comparator_gbp = None
    if comparator is not None:
        _finite(comparator.gbp, comparator.name)
        record = mover.bring(
            comparator.name,
            comparator.basis,
            series=comparator.series,
            edition=edition,
            reference_date=reference_date,
        )
        comparator_gbp = mover.amount(comparator.gbp, record)
    return parts, comparator_gbp


def check_ledger(
    blocks: Sequence[LandBlock],
    *,
    index: PriceIndex,
    target: ComparisonBasis,
    tolerance: float,
    edition: str,
    comparator: Figure | None = None,
    adjustments: Sequence[Adjustment] = (),
) -> LedgerCheck:
    """The included blocks' total on one basis, beside ``comparator``.

    Each included block and the comparator must state their basis as a
    comparison input does and come from ``edition``, the one balance sheet
    edition the ledger reads, whatever their series. A block from another
    source comes in only by a recorded edition adjustment. Flags land
    counted twice, mixed vintages, differing UK splits and a total outside
    ``tolerance`` of the comparator.
    """
    tolerance = _check_tolerance(tolerance)
    _check_target(target, index)
    if _blank(edition):
        raise ValueError("The ledger must name the one edition its blocks come from.")
    _check_blocks(blocks)
    mover = _Mover(target, index, adjustments)
    parts, comparator_gbp = _bring_ledger(mover, blocks, comparator, edition=edition)
    total = math.fsum(parts.values())
    used = mover.finish()
    flags = [
        flag
        for flag in (_vintage_flag(mover.records), _split_flag(mover.records))
        if flag is not None
    ]
    flags += _double_count_flags(blocks)
    ratio = None
    if comparator_gbp is not None:
        name = "ledger_total_over_comparator"
        ratio = _ratio(name, total, comparator_gbp, flags)
        if ratio is not None:
            flags += _tolerance_flags({name: ratio}, tolerance)
        comparator_gbp *= mover.to_target
    return LedgerCheck(
        parts=mover.target_amounts(parts),
        total=total * mover.to_target,
        comparator=comparator_gbp,
        ratio=ratio,
        inputs=tuple(mover.records),
        adjustments=used,
        flags=tuple(flags),
    )


# ----------------------------------------------------------------------------
# The comparison


def compare_land_levels(
    stock: StockTableLand,
    accounts: SectorAccounts,
    index: PriceIndex,
    target: ComparisonBasis,
    *,
    tolerance: float,
    landlord_coverage: LandlordCoverage | None = None,
    ledger_blocks: Sequence[LandBlock] = (),
    ledger_comparator: Figure | None = None,
    adjustments: Sequence[Adjustment] = (),
    land_cap_share: float = DEFAULT_LAND_CAP_SHARE,
    household_lower_reference: LowerReference | None = None,
) -> LandLevelComparison:
    """Routes (a) and (b), ONS's land under dwellings and the household
    sector, in England and Wales on ``target``'s stock date and price year.

    ``tolerance`` is the largest |ratio − 1| a route's ratio to ONS (and to
    the other route) may show before it is flagged. ``landlord_coverage`` is
    the share of privately rented land the households sector holds; without
    it the household sector counts owner-occupied land alone and says so.
    ``ledger_blocks`` (for example non-financial corporations' land) are
    summed with the household sector's land, each route in turn, beside
    ``ledger_comparator``; blocks that hold the same segment are flagged.
    Every ONS figure, included ledger block and comparator must come from
    the accounts' edition and state their reference date, unless adjusted.

    With the stock table's cells, route (b)'s factor is checked in each cell
    against its value and against ``land_cap_share``, the land overlay's cap
    on a home's land share (default
    :data:`~microcosm.build.uk_runtime.household_land_overlay.DEFAULT_LAND_CAP_SHARE`).
    ``household_lower_reference`` is a floor for the household sector's
    land; it must state the accounts' reference date, unless adjusted. With
    neither it nor ONS's households' land under dwellings, the household
    check runs on ceilings only and the result says so.
    """
    tolerance = _check_tolerance(tolerance)
    cap = _check_cap(land_cap_share)
    _check_target(target, index)
    _check_stock(stock)
    _check_accounts(accounts)
    _check_coverage(landlord_coverage)
    _check_lower_reference(household_lower_reference)
    _check_blocks(ledger_blocks)
    if any(block.name == HOUSEHOLD_BLOCK for block in ledger_blocks):
        raise ValueError(f"{HOUSEHOLD_BLOCK} is the comparison's own block.")
    if ledger_comparator is not None and not ledger_blocks:
        raise ValueError("A ledger comparator needs ledger blocks.")

    mover = _Mover(target, index, adjustments)
    stock_record = mover.bring(STOCK_TABLE, stock.basis, edition=target.stock_edition)
    land_a = {t: mover.amount(float(stock.land[t]), stock_record) for t in TENURES}
    value = {t: mover.amount(float(stock.value[t]), stock_record) for t in TENURES}

    ons_records: dict[str, InputRecord] = {}

    def ons_figure(figure: Figure) -> float:
        record = mover.bring(
            figure.name,
            figure.basis,
            series=figure.series,
            edition=accounts.edition,
            reference_date=accounts.reference_date,
        )
        ons_records[figure.name] = record
        return mover.amount(figure.gbp, record)

    def split_of(*figures: Figure) -> dict[str, dict[str, object]]:
        return {
            figure.name: {
                "share": ons_records[figure.name].split,
                "basis": ons_records[figure.name].split_basis,
            }
            for figure in figures
        }

    lud = {code: ons_figure(f) for code, f in accounts.land_under_dwellings.items()}
    dwellings = {code: ons_figure(f) for code, f in accounts.dwellings.items()}
    e44n = (
        None if accounts.household_land is None else ons_figure(accounts.household_land)
    )
    lower: float | None = None
    lower_record: InputRecord | None = None
    if household_lower_reference is not None:
        floor_figure = household_lower_reference.figure
        lower_record = mover.bring(
            floor_figure.name,
            floor_figure.basis,
            series=floor_figure.series,
            reference_date=accounts.reference_date,
        )
        lower = mover.amount(floor_figure.gbp, lower_record)

    ledger_parts, comparator_gbp = _bring_ledger(
        mover,
        ledger_blocks,
        ledger_comparator,
        edition=accounts.edition,
        reference_date=accounts.reference_date,
    )
    used = mover.finish()

    flags: list[Flag] = [
        flag
        for flag in (_vintage_flag(mover.records), _split_flag(mover.records))
        if flag is not None
    ]

    # Routes (a) and (b).
    carry = mover.to_target
    total_land_a = math.fsum(land_a.values())
    total_value = math.fsum(value.values())
    buildings = math.fsum(float(stock.value[t]) - float(stock.land[t]) for t in TENURES)
    buildings = mover.amount(buildings, stock_record)
    ons_land = lud[TOTAL_ECONOMY]
    ons_dwellings = dwellings[TOTAL_ECONOMY]
    if ons_land + ons_dwellings <= 0:
        raise ValueError("ONS's land under dwellings and dwellings are both zero.")
    ons_ratio = ons_land / (ons_land + ons_dwellings)
    total_land_b = ons_ratio * total_value
    if total_land_a > 0:
        rescale = total_land_b / total_land_a
        land_b = {t: land_a[t] * rescale for t in TENURES}
    else:
        rescale = None
        land_b = {t: ons_ratio * value[t] for t in TENURES}
    for tenure in TENURES:
        if _above(land_b[tenure], value[tenure]):
            flags.append(
                Flag(
                    "rescaled_land_above_value",
                    tenure,
                    {"land": land_b[tenure] * carry, "value": value[tenure] * carry},
                )
            )
    flags += _cell_flags(stock.cells, rescale, ons_ratio, cap)
    routes: dict[str, float | None] = {
        "stock_value": total_value * carry,
        "route_a_land": total_land_a * carry,
        "route_a_implied_buildings": buildings * carry,
        "ons_land_under_dwellings": ons_land * carry,
        "ons_dwellings": ons_dwellings * carry,
        "ons_land_ratio": ons_ratio,
        "route_b_land": total_land_b * carry,
        "route_b_rescale": rescale,
    }
    by_tenure = {
        "value": mover.target_amounts(value),
        "route_a_land": mover.target_amounts(land_a),
        "route_b_land": mover.target_amounts(land_b),
    }

    ratios: dict[str, float] = {}

    def compare_ratio(name: str, numerator: float, denominator: float) -> None:
        ratio = _ratio(name, numerator, denominator, flags)
        if ratio is not None:
            ratios[name] = ratio

    compare_ratio("route_a_over_ons", total_land_a, ons_land)
    compare_ratio("route_b_over_ons", total_land_b, ons_land)
    compare_ratio("route_a_over_route_b", total_land_a, total_land_b)
    compare_ratio(
        "route_a_implied_buildings_over_ons_dwellings", buildings, ons_dwellings
    )

    # (c) The household sector.
    share = 0.0 if landlord_coverage is None else float(landlord_coverage.share)
    rental_segments = (
        frozenset() if landlord_coverage is None else landlord_coverage.effective_covers
    )
    if landlord_coverage is None:
        flags.append(
            Flag(
                "landlord_coverage_absent",
                "household_sector",
                {"counted": "owner-occupied land alone"},
            )
        )
    missing = []
    if e44n is None:
        missing.append("E44N")
    if HOUSEHOLDS not in dwellings:
        missing.append("S.14 dwellings")
    if missing:
        flags.append(
            Flag(
                "household_comparison_missing", "household_sector", {"missing": missing}
            )
        )
    household_land = {
        route: land[TENURES[0]] + share * land[TENURES[1]]
        for route, land in (("route_a", land_a), ("route_b", land_b))
    }
    household_value = value[TENURES[0]] + share * value[TENURES[1]]
    value_bound = (
        None
        if e44n is None or HOUSEHOLDS not in dwellings
        else dwellings[HOUSEHOLDS] + e44n
    )
    household: dict[str, float | None] = {
        "landlord_share": None if landlord_coverage is None else share,
        "land_route_a": household_land["route_a"] * carry,
        "land_route_b": household_land["route_b"] * carry,
        "value": household_value * carry,
        "ons_land_under_dwellings": (
            lud[HOUSEHOLDS] * carry if HOUSEHOLDS in lud else None
        ),
        "ons_dwellings": (
            dwellings[HOUSEHOLDS] * carry if HOUSEHOLDS in dwellings else None
        ),
        "ons_household_land_e44n": None if e44n is None else e44n * carry,
        "ons_dwellings_plus_e44n": None if value_bound is None else value_bound * carry,
        "lower_reference": None if lower is None else lower * carry,
    }
    if HOUSEHOLDS in lud:
        for route, amount in household_land.items():
            compare_ratio(
                f"household_{route}_over_ons_household_land", amount, lud[HOUSEHOLDS]
            )

    # Bounds apply to amounts, including zero. Their ratios are descriptive
    # and do not take part in the two-sided tolerance check.
    bounds: dict[str, float] = {}
    ceilings: list[str] = []

    def check_bound(
        name: str, amount: float, limit: float, label: str, *figures: Figure
    ) -> None:
        ceilings.append(name)
        ratio = _ratio(name, amount, limit, flags)
        if ratio is not None:
            bounds[name] = ratio
        if _above(amount, limit):
            flags.append(
                Flag(
                    "above_upper_bound",
                    name,
                    {
                        "amount": amount * carry,
                        "limit": limit * carry,
                        "ratio": ratio,
                        "bound": label,
                        "splits": split_of(*figures),
                    },
                )
            )

    if accounts.household_land is not None and e44n is not None:
        for route, amount in household_land.items():
            check_bound(
                f"household_{route}_land_over_e44n",
                amount,
                e44n,
                "E44N, carried to England and Wales by its split, still holds "
                "households' land beyond that under dwellings, such as land "
                "under other buildings and farmland",
                accounts.household_land,
            )
        if value_bound is not None:
            check_bound(
                "household_value_over_ons_dwellings_plus_e44n",
                household_value,
                value_bound,
                "Households' dwellings plus E44N, each carried to England and "
                "Wales by its split. E44N also holds households' land beyond "
                "that under dwellings, such as land under other buildings and farmland",
                accounts.dwellings[HOUSEHOLDS],
                accounts.household_land,
            )

    # The floor: a lower reference where given. Its ratio is descriptive too.
    if lower is not None and lower_record is not None:
        assert household_lower_reference is not None
        for route, amount in household_land.items():
            name = f"household_{route}_land_over_lower_reference"
            ratio = _ratio(name, amount, lower, flags)
            if ratio is not None:
                bounds[name] = ratio
            if _above(lower, amount):
                flags.append(
                    Flag(
                        "below_lower_bound",
                        name,
                        {
                            "amount": amount * carry,
                            "limit": lower * carry,
                            "ratio": ratio,
                            "bound": household_lower_reference.provenance,
                            "splits": {
                                lower_record.name: {
                                    "share": lower_record.split,
                                    "basis": lower_record.split_basis,
                                }
                            },
                        },
                    )
                )
    if HOUSEHOLDS not in lud and lower is None:
        flags.append(
            Flag(
                "household_check_one_sided",
                "household_sector",
                {
                    "ran": sorted(ceilings),
                    "missing": [
                        f"{HOUSEHOLDS} land under dwellings",
                        "a lower reference",
                    ],
                    "consequence": (
                        "the household check catches land that is too high, not "
                        "land that is too low, so it cannot separate the routes"
                    ),
                },
            )
        )

    # The ledger: the household sector's land, each route, with the blocks.
    ledger = None
    if ledger_blocks:
        own = LandBlock(
            Figure(
                HOUSEHOLD_BLOCK,
                household_land["route_a"] * carry,
                Basis(
                    ENGLAND_AND_WALES,
                    target.stock_date,
                    target.price_year,
                    stock.basis.edition,
                    UkSplit.native(),
                ),
            ),
            frozenset({"owner_occupied_homes"}) | rental_segments,
        )
        everything = [own, *ledger_blocks]
        flags += _double_count_flags(everything)
        others = math.fsum(ledger_parts.values())
        totals = {route: household_land[route] + others for route in household_land}
        ledger = {
            "parts": {
                HOUSEHOLD_BLOCK: mover.target_amounts(household_land),
                **mover.target_amounts(ledger_parts),
            },
            "covers": {block.name: sorted(block.covers) for block in everything},
            "included": [block.name for block in everything if block.included],
            "total_route_a": totals["route_a"] * carry,
            "total_route_b": totals["route_b"] * carry,
            "comparator": None if comparator_gbp is None else comparator_gbp * carry,
        }
        if comparator_gbp is not None:
            for route, total in totals.items():
                compare_ratio(f"ledger_{route}_over_comparator", total, comparator_gbp)

    flags += _tolerance_flags(ratios, tolerance)
    ratios.update(bounds)
    basis = {
        "geography": target.geography,
        "stock_date": target.stock_date,
        "price_year": target.price_year,
        "price_index": {
            "name": index.name,
            "edition": index.edition,
            "geography": index.geography,
        },
        "ons_edition": accounts.edition,
        "ons_reference_date": accounts.reference_date,
        "stock_variant": stock.variant,
        "stock_edition": stock.basis.edition,
        "landlord_coverage": (
            None
            if landlord_coverage is None
            else {
                "share": share,
                "basis": landlord_coverage.basis,
                "covers": sorted(landlord_coverage.covers),
                "effective_covers": sorted(rental_segments),
            }
        ),
        "tolerance": tolerance,
        "land_cap_share": cap,
        "stock_cells": None if stock.cells is None else len(stock.cells.names),
        "household_lower_reference": (
            None
            if household_lower_reference is None
            else {
                "name": household_lower_reference.figure.name,
                "provenance": household_lower_reference.provenance,
            }
        ),
    }
    return LandLevelComparison(
        basis=basis,
        inputs=tuple(mover.records),
        adjustments=used,
        routes=routes,
        by_tenure=by_tenure,
        household=household,
        ledger=ledger,
        ratios=ratios,
        flags=tuple(flags),
    )


# ----------------------------------------------------------------------------
# The committed stock cells


def _resource_labels(kind: str, digest: str, payload: bytes | None) -> tuple[str, str]:
    """The stock date and price year the resource a block was loaded from
    states, tied to the block by its digest.

    ``payload`` is the resource's bytes; ``None`` reads the committed one.
    """

    name = STOCK_CELL_RESOURCES[kind]
    if _blank(digest):
        raise ValueError(
            f"The {kind} block records no digest, so the resource its labels "
            "come from is unknown."
        )
    if payload is None:
        payload = (
            importlib_resources.files("microcosm.build.uk").joinpath(name).read_bytes()
        )
    data = json.loads(payload.decode("utf-8"))
    if resource_digest(data) != digest:
        raise ValueError(
            f"The {kind} block was not loaded from this {name}: their digests differ."
        )
    stock_date, basis_year = data.get("stock_date"), data.get("basis_year")
    if not isinstance(stock_date, str) or not _is_iso_date(stock_date):
        raise ValueError(f"{name} states no ISO stock_date.")
    if isinstance(basis_year, bool) or not (
        isinstance(basis_year, int)
        or (isinstance(basis_year, str) and basis_year.isdecimal())
    ):
        raise ValueError(f"{name} states no basis_year.")
    return stock_date, str(basis_year)


def stock_table_land_from_cells(
    value: StockCellValues,
    structure: StockCellStructure,
    *,
    stock_date: str | None = None,
    price_year: str | None = None,
    value_payload: bytes | None = None,
    structure_payload: bytes | None = None,
) -> StockTableLand:
    """The central case's land and value by tenure, summed over the stock
    cell blocks (:mod:`microcosm.build.uk_runtime.stock_cells`), with each
    cell's land share and homes (:class:`StockCells`).

    A cell's private homes split by its owner-occupied share; each
    authority's social homes are one cell. A cell with no homes is left out.
    The stock date and price year are the resources' top-level
    ``stock_date`` and ``basis_year``: the loaders drop them, so they are
    read again from the resources the blocks were loaded from, by default
    the committed ones, or ``value_payload`` and ``structure_payload``. Each
    block's digest must match its resource, and the two resources must
    agree. ``stock_date`` and ``price_year``, when given, are a check: a
    label that differs from the resources' is refused.
    """
    import numpy as np

    if structure.value_block_sha256 != value.digest:
        raise ValueError("The structure block was built on another value block.")
    if len(structure.land_per_home) != len(value.mean_value):
        raise ValueError("The structure block does not align with the value block.")
    if set(structure.social) != set(value.social):
        raise ValueError("The two blocks' social homes are in different authorities.")
    labels = {
        "value": _resource_labels("value", value.digest, value_payload),
        "structure": _resource_labels("structure", structure.digest, structure_payload),
    }
    if labels["value"] != labels["structure"]:
        raise ValueError(
            "The value and structure resources state different stock dates or "
            f"price years: {labels}."
        )
    read_date, read_year = labels["value"]
    for what, given, read in (
        ("stock_date", stock_date, read_date),
        ("price_year", price_year, read_year),
    ):
        if given is not None and given != read:
            raise ValueError(
                f"The {what} {given!r} is not the stock cell resources' {read!r}."
            )

    private = np.asarray(value.private_count, dtype=float)
    owner = private * np.asarray(value.owner_share, dtype=float)
    rented = private - owner
    land_per_home = np.asarray(structure.land_per_home, dtype=float)
    value_per_home = np.asarray(value.mean_value, dtype=float)
    social_count = {la: count for la, (count, _mean) in value.social.items()}
    land = {
        "owner_occupied": float((owner * land_per_home).sum()),
        "privately_rented": float((rented * land_per_home).sum()),
        "social": float(
            sum(social_count[la] * row[3] for la, row in structure.social.items())
        ),
    }
    worth = {
        "owner_occupied": float((owner * value_per_home).sum()),
        "privately_rented": float((rented * value_per_home).sum()),
        "social": float(sum(count * mean for count, mean in value.social.values())),
    }

    def share(land_one: float, value_one: float, name: str) -> float:
        if value_one > 0:
            return float(land_one) / float(value_one)
        if land_one > 0:
            raise ValueError(f"Stock cell {name} has land but no value.")
        return 0.0

    names: list[str] = []
    shares: list[float] = []
    per_home: list[float] = []
    homes: dict[str, list[float]] = {tenure: [] for tenure in TENURES}
    for row in range(len(private)):
        if private[row] <= 0:
            continue
        name = f"{value.msoa[row]}:{value.band[row]}"
        names.append(name)
        shares.append(share(land_per_home[row], value_per_home[row], name))
        per_home.append(float(value_per_home[row]))
        homes["owner_occupied"].append(float(owner[row]))
        homes["privately_rented"].append(float(rented[row]))
        homes["social"].append(0.0)
    for la in sorted(value.social):
        count, mean = value.social[la]
        if count <= 0:
            continue
        name = f"social:{la}"
        names.append(name)
        shares.append(share(structure.social[la][3], mean, name))
        per_home.append(float(mean))
        homes["owner_occupied"].append(0.0)
        homes["privately_rented"].append(0.0)
        homes["social"].append(float(count))
    edition = (
        f"stock cells: value block {value.digest[:12]}, "
        f"structure block {structure.digest[:12]}"
    )
    return StockTableLand(
        variant="central",
        land=land,
        value=worth,
        basis=Basis(ENGLAND_AND_WALES, read_date, read_year, edition, UkSplit.native()),
        cells=StockCells(
            names=tuple(names),
            land_share=tuple(shares),
            value_per_home=tuple(per_home),
            homes={tenure: tuple(counts) for tenure, counts in homes.items()},
        ),
    )
