"""Look up land under owner households' main homes after the solve (#1521).

For England and Wales owners with a positive home value, take the key the
area home values (G8) read: the (MSOA, council tax band) cell where the band
is available (observed on FRS rows, drawn by the housing shell on SPI
copies) and the cell holds owner-occupied homes
(``area_home_values.home_value_keys`` with ``home_value_band_available``).
The central land is the cell's land per home, capped at ``land_cap_share``
times the home's value (workstream 4 of #1521). The default share is 0.9, so
the building is at least a tenth of every home's value. G8 and the regional
uprating leave a cell reader's home value at its cell's knots, at the value
block's prices, so the land per home and the value have one price basis.

Two variants go beside it, each a land share times the home's value. Land
at the share uses the cell's share. At a common price basis, its weighted
total is the cell's owner-occupied land when the weights reproduce the
cell's owner count and the weighted mean home value is the cell mean. Land
at the rank uses the share of the home's value decile. Each share is land
per home divided by mean value. G8 supplies the keyed rank in
``main_residence_value_slice_point``. Only cell rows use it, and only for
land at the rank. Deciles come from the pool for the cell's means, which
can differ from the pool for G8's knots. An empty decile uses the nearest
filled one, choosing the lower on a tie. A cell with no filled decile uses
its central share.

Other eligible owners take their region's land share times their home value
in every column, capped in the central one as above. The source records why
G8 read a constituency point. Prefer the MSOA's region, falling back to the
household's region for an unknown MSOA. Outside England and Wales the
engine retains its own fallback (see :data:`COVERED_SOURCES`).

The summary counts distinct source households among geographic clone 0's
rows of positive weight, rounded or banded as ``receipt_counts`` rounds
counts.

Callers supply both stock blocks. Only a post-solve step may load the
structure block. See docs/uk-household-land-overlay-1521.md for wiring.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import pandas as pd

from microcosm.build import residual_land
from microcosm.build.uk_runtime.area_home_values import (
    BAND_OBSERVED_COLUMN,
    FRS_REGION_TO_KNOTS_REGION,
    HOME_VALUE_SOURCES,
    SUPPORT_CHANNEL_COLUMN,
    UKHomeValueCellKeys,
    home_value_band_available,
    home_value_cell_keys,
    home_value_keys,
)
from microcosm.build.uk_runtime.frs_area_draw_columns import (
    FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN,
)
from microcosm.build.uk_runtime.geographic_clones import ladder_clone_index_column
from microcosm.build.uk_runtime.property_localisation import (
    SLICE_POINT_COLUMN,
    owner_mask,
)
from microcosm.build.uk_runtime.receipt_counts import (
    UK_COUNTED_AMONG_CLONE_ZERO,
    distinct_count,
    extreme_count,
    rounded_count,
    small_cell_share,
)
from microcosm.build.uk_runtime.stock_cells import StockCellStructure, StockCellValues
from microcosm.frame.concepts import SOURCE_HOUSEHOLD_ID_COLUMN

__all__ = [
    "COVERED_SOURCES",
    "DEFAULT_COLUMNS",
    "DEFAULT_LAND_CAP_SHARE",
    "LAND_AT_RANK_COLUMN",
    "LAND_AT_SHARE_COLUMN",
    "LAND_BEFORE_CAP_COLUMN",
    "LAND_COLUMN",
    "LAND_SHARE_COLUMN",
    "LandOverlay",
    "LandOverlayCells",
    "LandOverlaySummary",
    "METHOD_VERSION",
    "OUTPUT_COLUMNS",
    "OverlayColumns",
    "RANK_BIN_COLUMN",
    "RANK_OUTPUT_COLUMNS",
    "REGION_SOURCES",
    "SOURCES",
    "SOURCE_BAND_NOT_OBSERVED",
    "SOURCE_CELL",
    "SOURCE_CELL_MISSING",
    "SOURCE_CELL_WITHOUT_OWNER_HOMES",
    "SOURCE_COLUMN",
    "SOURCE_NOT_OWNER",
    "SOURCE_NO_HOME_VALUE",
    "SOURCE_OUTSIDE_ENGLAND_WALES",
    "main_residence_land",
    "overlay_cells",
]

METHOD_VERSION = "uk-household-land-overlay-v3"

#: The engine input the plan names, and the sidecar columns beside it: land
#: at the share and at the rank, the row's source, the share land at the
#: share reads and the rank bin land at the rank reads.
LAND_COLUMN = "main_residence_land_value"
#: The central land before the cap: the cell's land per home on a row read at
#: its cell, its region's share × its home's value on a fallback row, and zero
#: elsewhere. The central land is it capped, so the cap's effect on a row is
#: the difference (the second review of microcosm#2115).
LAND_BEFORE_CAP_COLUMN = "main_residence_land_value_before_cap"
LAND_AT_SHARE_COLUMN = "main_residence_land_value_at_share"
LAND_AT_RANK_COLUMN = "main_residence_land_value_at_rank"
SOURCE_COLUMN = "main_residence_land_source"
LAND_SHARE_COLUMN = "main_residence_land_share"
RANK_BIN_COLUMN = "main_residence_land_rank_bin"
OUTPUT_COLUMNS = (
    LAND_COLUMN,
    LAND_BEFORE_CAP_COLUMN,
    LAND_AT_SHARE_COLUMN,
    LAND_AT_RANK_COLUMN,
    SOURCE_COLUMN,
    LAND_SHARE_COLUMN,
    RANK_BIN_COLUMN,
)
#: The columns only land at the rank writes; the frame omits them without it.
RANK_OUTPUT_COLUMNS = (LAND_AT_RANK_COLUMN, RANK_BIN_COLUMN)
#: The share of a home's value its central land is capped at (workstream 4
#: of #1521): the building is at least a tenth of every home's value.
DEFAULT_LAND_CAP_SHARE = 0.9

#: Where each row's main-home land comes from: its (MSOA, band) cell, read
#: where the area home values (G8) read the cell; else its region's share, for
#: the first of G8's reasons that holds; else none. "Band not observed" is
#: G8's reason: the band is neither observed nor drawn on an SPI copy.
SOURCE_CELL = "cell"
SOURCE_BAND_NOT_OBSERVED = "region_band_not_observed"
SOURCE_CELL_MISSING = "region_cell_missing"
SOURCE_CELL_WITHOUT_OWNER_HOMES = "region_cell_without_owner_homes"
SOURCE_NOT_OWNER = "not_owner"
SOURCE_NO_HOME_VALUE = "no_home_value"
SOURCE_OUTSIDE_ENGLAND_WALES = "outside_england_wales"
#: The owners that take their region's land share.
REGION_SOURCES = (
    SOURCE_BAND_NOT_OBSERVED,
    SOURCE_CELL_MISSING,
    SOURCE_CELL_WITHOUT_OWNER_HOMES,
)
SOURCES = (
    SOURCE_CELL,
    *REGION_SOURCES,
    SOURCE_NOT_OWNER,
    SOURCE_NO_HOME_VALUE,
    SOURCE_OUTSIDE_ENGLAND_WALES,
)
#: The rows whose main-home land this overlay states, zero included. Outside
#: England and Wales it states none, and the engine keeps its own fallback.
COVERED_SOURCES = frozenset(
    {SOURCE_CELL, *REGION_SOURCES, SOURCE_NOT_OWNER, SOURCE_NO_HOME_VALUE}
)
#: The land source of each of G8's sources (``HOME_VALUE_SOURCES``).
_SOURCE_OF_HOME_VALUE_SOURCE = MappingProxyType(
    {
        "msoa_band_cell": SOURCE_CELL,
        "constituency_band_not_observed": SOURCE_BAND_NOT_OBSERVED,
        "constituency_cell_missing": SOURCE_CELL_MISSING,
        "constituency_cell_without_owner_homes": SOURCE_CELL_WITHOUT_OWNER_HOMES,
    }
)
#: The land source of each of G8's source codes, which count from 1.
_SOURCE_OF_HOME_VALUE_CODE = np.array(
    ["", *(_SOURCE_OF_HOME_VALUE_SOURCE[name] for name in HOME_VALUE_SOURCES)],
    dtype=object,
)


@dataclass(frozen=True)
class OverlayColumns:
    """Household inputs.

    ``channel`` marks the SPI copies, whose band the housing shell drew and
    G8 reads. ``rank`` names the keyed slice point supplied by G8, read only
    for land at the rank. The summary counts the distinct
    ``source_household`` among the rows ``clone`` gives index 0 (every row,
    where the frame carries no clone index).
    """

    tenure: str = "tenure_type"
    region: str = "region"
    msoa: str = "msoa_code"
    band: str = "council_tax_band"
    band_observed: str = FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN
    channel: str = SUPPORT_CHANNEL_COLUMN
    value: str = "main_residence_value"
    rank: str = SLICE_POINT_COLUMN
    source_household: str = SOURCE_HOUSEHOLD_ID_COLUMN
    clone: str = ladder_clone_index_column("household")


#: The column names the dense UK line's household frame uses.
DEFAULT_COLUMNS = OverlayColumns()


@dataclass(frozen=True)
class LandOverlayCells:
    """The land shares the overlay reads, one row per stock cell.

    ``land_share`` is each cell's land per home over its mean value;
    ``land_share_by_rank_bin`` the same along the value rank (cells × bins,
    NaN where a bin holds no sold home); ``nearest_filled_bin`` the bin each
    bin reads (itself when filled, -1 when the cell has none);
    ``region_land_share`` the owner-occupied stock's land over its value by
    region code. All shares lie in [0, 1]. ``owner_homes`` is each cell's
    private homes × owner share, which G8's key rule reads, and
    ``home_value_cells`` the cells as G8 keys them;
    ``rank_pool_differs`` marks the cells whose means (and so rank bins) and
    knots come from different pools, None when the value block does not say.
    """

    keys: pd.MultiIndex = field(repr=False)
    home_value_cells: UKHomeValueCellKeys = field(repr=False)
    owner_homes: np.ndarray = field(repr=False)
    rank_pool_differs: np.ndarray | None = field(repr=False)
    land_per_home: np.ndarray = field(repr=False)
    land_share: np.ndarray = field(repr=False)
    land_share_by_rank_bin: np.ndarray = field(repr=False)
    nearest_filled_bin: np.ndarray = field(repr=False)
    msoa_region: Mapping[str, str] = field(repr=False)
    region_land_share: Mapping[str, float]
    kappa: float
    rank_bins: int
    value_block_sha256: str
    structure_block_sha256: str


def _share(land: np.ndarray, value: np.ndarray) -> np.ndarray:
    """``land ÷ value`` in [0, 1], 0 where the value is not positive."""
    out = np.zeros(np.shape(value), dtype=float)
    np.divide(land, value, out=out, where=value > 0)
    return np.clip(out, 0.0, 1.0)


def _nearest_filled(filled: np.ndarray) -> np.ndarray:
    """Each bin's nearest filled bin in its row, the lower on a tie; -1 where
    the row has none."""
    bins = filled.shape[1]
    index = np.arange(bins)
    distance = np.abs(index[:, None] - index[None, :]).astype(float)
    # cells × reading bin × candidate bin; argmin takes the first, lower, tie.
    candidates = np.where(filled[:, None, :], distance[None, :, :], np.inf)
    nearest = np.argmin(candidates, axis=2)
    return np.where(filled.any(axis=1)[:, None], nearest, -1)


def overlay_cells(
    value: StockCellValues,
    structure: StockCellStructure,
    *,
    kappa: float | None = None,
) -> LandOverlayCells:
    """The land shares of each stock cell, at the block's cost level or ``kappa``.

    At the block's own level the central land per home is the block's; at
    another level (TPA's own costs are κ = 1) it is ``max(0, mean value −
    κ × unit cost)``, as the builder takes it. The rank bins always use the
    level stated.
    """

    rows = len(value.msoa)
    if len(structure.land_per_home) != rows:
        raise ValueError("The structure block does not align with the value block.")
    if structure.value_block_sha256 != value.digest:
        raise ValueError("The structure block was built on another value block.")
    if structure.value_by_rank_bin is None or structure.unit_cost_by_rank_bin is None:
        raise ValueError(
            "The structure block carries no rank bins, which land at the rank reads."
        )
    if structure.value_by_rank_bin.shape[0] != rows:
        raise ValueError("The rank bins do not align with the cells.")
    level = structure.kappa if kappa is None else float(kappa)
    mean_value = value.mean_value
    if kappa is None:
        land = np.asarray(structure.land_per_home, dtype=float)
    else:
        land = residual_land.land_per_unit(mean_value, structure.unit_cost, level)
    land_share = _share(land, mean_value)

    bin_value = structure.value_by_rank_bin
    filled = np.isfinite(bin_value)
    bin_land = residual_land.land_per_unit(
        np.nan_to_num(bin_value), np.nan_to_num(structure.unit_cost_by_rank_bin), level
    )
    bin_share = np.where(filled, _share(bin_land, np.nan_to_num(bin_value)), np.nan)

    owners = value.private_count * value.owner_share
    region_of_cell = np.array([value.msoa_region[code] for code in value.msoa])
    totals = (
        pd.DataFrame(
            {
                "region": region_of_cell,
                "land": owners * land,
                "value": owners * mean_value,
            }
        )
        .groupby("region", sort=True)[["land", "value"]]
        .sum()
    )
    region_share = _share(totals["land"].to_numpy(), totals["value"].to_numpy())
    if value.means_level is None or value.knots_level is None:
        pool_differs = None
    else:
        pool_differs = np.asarray(value.means_level) != np.asarray(value.knots_level)
    home_value_cells = home_value_cell_keys(value)
    return LandOverlayCells(
        keys=pd.MultiIndex.from_arrays(
            [value.msoa.astype(str), value.band.astype(str)], names=("msoa", "band")
        ),
        home_value_cells=home_value_cells,
        owner_homes=home_value_cells.owner_homes,
        rank_pool_differs=pool_differs,
        land_per_home=land,
        land_share=land_share,
        land_share_by_rank_bin=bin_share,
        nearest_filled_bin=_nearest_filled(filled),
        msoa_region=MappingProxyType(dict(value.msoa_region)),
        region_land_share=MappingProxyType(
            {
                str(code): float(share)
                for code, share in zip(totals.index, region_share, strict=True)
            }
        ),
        kappa=level,
        rank_bins=int(bin_value.shape[1]),
        value_block_sha256=value.digest,
        structure_block_sha256=structure.digest,
    )


@dataclass(frozen=True)
class LandOverlaySummary:
    """The overlay's counts and the share of land its cap removes.

    Each count is of the distinct source households behind geographic clone
    0's rows of positive weight (``counted_among``), rounded or banded as
    ``receipt_counts`` rounds counts: zero exact, then "<3" and "3-9".
    ``sources_by_land_source`` counts by the source of each row's land.
    ``sources_capped`` counts the rows whose central land the cap at
    ``land_cap_share`` times the home's value binds on, in the bands of a
    tail count (``extreme_count``). ``capped_land_share`` is the weighted
    share of the central land before the cap that the cap removes, to four
    decimals, or "<3" where one or two source households carry it.

    The rank counts are of rows read at their cell (source ``cell``).
    ``sources_rank_bin_moved``: rows whose own decile held no sold home and
    read the nearest filled one. ``sources_rank_cell_unbinned``: rows whose
    cell has no filled decile and read the cell's land share at the rank too.
    ``sources_rank_pool_differs``: rows whose cell reads its rank bins and its
    knots from different pools, so that their rank falls in two pools (None
    also when the value block does not carry the pools' levels). All three
    are None without land at the rank.
    """

    sources_by_land_source: Mapping[str, int | str]
    sources_capped: int | str
    capped_land_share: float | str
    sources_rank_bin_moved: int | str | None
    sources_rank_cell_unbinned: int | str | None
    sources_rank_pool_differs: int | str | None
    land_cap_share: float
    kappa: float
    counted_among: str = UK_COUNTED_AMONG_CLONE_ZERO
    method: str = METHOD_VERSION


@dataclass(frozen=True)
class LandOverlay:
    """The overlay's columns, aligned to the frame's index, and its counts."""

    frame: pd.DataFrame
    summary: LandOverlaySummary


def _string_column(frame: pd.DataFrame, column: str) -> np.ndarray:
    return frame[column].astype("string").fillna("").to_numpy(dtype=object).astype(str)


def _clone_zero(frame: pd.DataFrame, column: str) -> np.ndarray:
    """Whether each row is geographic clone 0's: its index is 0, or the frame
    carries no index (one clone)."""

    if column not in frame.columns:
        return np.ones(len(frame), dtype=bool)
    clone = frame[column]
    if clone.isna().any():
        raise ValueError(f"{column} has a gap; the summary counts clone 0's rows.")
    return clone.to_numpy(dtype=np.int64) == 0


def main_residence_land(
    households: pd.DataFrame,
    cells: LandOverlayCells,
    *,
    weights: np.ndarray,
    columns: OverlayColumns = DEFAULT_COLUMNS,
    land_cap_share: float = DEFAULT_LAND_CAP_SHARE,
    at_rank: bool = True,
) -> LandOverlay:
    """Each household's main-home land: central, at the share and at the rank.

    ``households`` holds one row per household (clone), with the columns
    ``columns`` names. ``weights`` are its household weights in row order;
    only the summary reads them. Every row is computed from its own columns
    and the cells alone, so the result does not depend on the row order. The
    central land is capped at ``land_cap_share`` times the home's value, a
    share in (0, 1]. With ``at_rank`` false, the rank column is not read and
    the frame carries no :data:`RANK_OUTPUT_COLUMNS`. Otherwise the rank is
    read only on rows read at their cell, where it must lie in [0, 1]; on
    every other row it is G8's point in the constituency, or none, and is
    not read.
    """

    cap_share = float(land_cap_share)
    if not 0.0 < cap_share <= 1.0:
        raise ValueError(
            "land_cap_share must lie in (0, 1]: the share of a home's value "
            "its central land may reach."
        )
    needed = [
        columns.tenure,
        columns.region,
        columns.msoa,
        columns.band,
        columns.band_observed,
        columns.channel,
        columns.value,
        columns.source_household,
    ]
    if at_rank:
        needed.append(columns.rank)
    missing = [name for name in needed if name not in households.columns]
    if missing:
        raise ValueError(f"The household land overlay needs the columns {missing}.")
    rows = len(households)
    weight = np.asarray(weights, dtype=float)
    if weight.shape != (rows,) or not np.all(np.isfinite(weight) & (weight >= 0)):
        raise ValueError(
            "The household land overlay reads one finite, non-negative weight "
            "per household row."
        )
    home_value = households[columns.value].to_numpy(dtype=float)
    if not np.all(np.isfinite(home_value)):
        raise ValueError(f"{columns.value} has a gap or an infinite value.")
    observed_column = households[columns.band_observed]
    if (
        not pd.api.types.is_bool_dtype(observed_column.dtype)
        or observed_column.isna().any()
    ):
        raise ValueError(f"{columns.band_observed} must be a complete boolean column.")
    sources = households[columns.source_household]
    if sources.isna().any():
        raise ValueError(
            f"{columns.source_household} has a gap; the summary counts source "
            "households by it."
        )
    sources = sources.to_numpy()

    region = _string_column(households, columns.region)
    region_code = np.array(
        [FRS_REGION_TO_KNOTS_REGION.get(name, "") for name in region], dtype=object
    )
    england_wales = region_code != ""
    owner = owner_mask(households[columns.tenure].to_numpy())
    looked_up = england_wales & owner & (home_value > 0)

    source = np.full(rows, SOURCE_NOT_OWNER, dtype=object)
    source[~england_wales] = SOURCE_OUTSIDE_ENGLAND_WALES
    source[england_wales & owner & ~(home_value > 0)] = SOURCE_NO_HOME_VALUE

    # G8's own key: its band rule, its cells and its reasons, in its order.
    available = home_value_band_available(
        pd.DataFrame(
            {
                BAND_OBSERVED_COLUMN: observed_column,
                SUPPORT_CHANNEL_COLUMN: households[columns.channel],
            },
            index=households.index,
        )
    )
    msoa = _string_column(households, columns.msoa)
    position, reason = home_value_keys(
        msoa_code=msoa,
        council_tax_band=_string_column(households, columns.band),
        band_available=available,
        cells=cells.home_value_cells,
    )
    key = _SOURCE_OF_HOME_VALUE_CODE[reason]
    source[looked_up] = key[looked_up]
    matched = looked_up & (key == SOURCE_CELL)
    fallback = looked_up & ~matched

    cell = position[matched]
    share = np.zeros(rows)
    share[matched] = cells.land_share[cell]
    uncapped = np.zeros(rows)
    uncapped[matched] = cells.land_per_home[cell]
    if fallback.any():
        fallback_region = np.array(
            [
                cells.msoa_region.get(code, region_code[i])
                for i, code in zip(
                    np.flatnonzero(fallback), msoa[fallback], strict=True
                )
            ],
            dtype=object,
        )
        unknown = sorted(set(fallback_region) - set(cells.region_land_share))
        if unknown:
            raise ValueError(
                f"No region land share for {unknown}; the stock table covers "
                "England and Wales by region code."
            )
        share[fallback] = np.array(
            [cells.region_land_share[code] for code in fallback_region], dtype=float
        )
        uncapped[fallback] = share[fallback] * home_value[fallback]
    cap = cap_share * home_value
    land = np.where(looked_up, np.minimum(uncapped, cap), 0.0)
    capped = looked_up & (uncapped > cap)

    columns_out = {
        LAND_COLUMN: land,
        LAND_BEFORE_CAP_COLUMN: uncapped.copy(),
        LAND_AT_SHARE_COLUMN: np.where(looked_up, share * home_value, 0.0),
    }
    moved = np.zeros(rows, dtype=bool)
    unbinned_rows = np.zeros(rows, dtype=bool)
    if at_rank:
        # Only these rows carry a cell rank. Other points may be absent.
        rank = households.loc[matched, columns.rank].to_numpy(
            dtype=float, na_value=np.nan
        )
        if not np.all(np.isfinite(rank) & (rank >= 0.0) & (rank <= 1.0)):
            raise ValueError(
                f"{columns.rank} must lie in [0, 1] on every row read at its "
                "cell: it is the area home values' keyed point in the cell."
            )
        bins = cells.rank_bins
        own_bin = np.minimum((rank * bins).astype(np.int64), bins - 1)
        read_bin = cells.nearest_filled_bin[cell, own_bin]
        unbinned = read_bin < 0
        at_rank_share = share.copy()
        at_rank_share[matched] = np.where(
            unbinned,
            cells.land_share[cell],
            cells.land_share_by_rank_bin[cell, np.maximum(read_bin, 0)],
        )
        rank_bin = np.full(rows, -1, dtype=np.int64)
        rank_bin[matched] = np.where(unbinned, -1, read_bin)
        moved[matched] = ~unbinned & (read_bin != own_bin)
        unbinned_rows[matched] = unbinned
        columns_out[LAND_AT_RANK_COLUMN] = np.where(
            looked_up, at_rank_share * home_value, 0.0
        )
    columns_out[SOURCE_COLUMN] = pd.Categorical(source, categories=SOURCES)
    columns_out[LAND_SHARE_COLUMN] = np.where(looked_up, share, 0.0)
    if at_rank:
        columns_out[RANK_BIN_COLUMN] = rank_bin
    frame = pd.DataFrame(columns_out, index=households.index)

    counted = _clone_zero(households, columns.clone)

    def sources_in(mask: np.ndarray) -> int:
        return distinct_count(sources, counted & mask, weight)

    pool_rows = np.zeros(rows, dtype=bool)
    if cells.rank_pool_differs is not None:
        pool_rows[matched] = cells.rank_pool_differs[cell]
    capped_sources = sources_in(capped)
    in_share = counted & looked_up
    # Exactly rounded sums, so the share does not depend on the row order.
    before_cap = math.fsum(weight[in_share] * uncapped[in_share])
    removed = math.fsum(weight[in_share] * (uncapped - land)[in_share])
    summary = LandOverlaySummary(
        sources_by_land_source=MappingProxyType(
            {name: rounded_count(sources_in(source == name)) for name in SOURCES}
        ),
        sources_capped=extreme_count(capped_sources),
        capped_land_share=small_cell_share(
            round(removed / before_cap, 4) if before_cap > 0 else 0.0,
            capped_sources,
        ),
        sources_rank_bin_moved=rounded_count(sources_in(moved)) if at_rank else None,
        sources_rank_cell_unbinned=(
            rounded_count(sources_in(unbinned_rows)) if at_rank else None
        ),
        sources_rank_pool_differs=(
            rounded_count(sources_in(pool_rows))
            if at_rank and cells.rank_pool_differs is not None
            else None
        ),
        land_cap_share=cap_share,
        kappa=cells.kappa,
    )
    return LandOverlay(frame=frame, summary=summary)
