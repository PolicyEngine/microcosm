"""A land value for each owner household's main home, as an overlay (microcosm#1521).

Workstream 4 of the land value tax plan: each owner household in England and
Wales takes its main home's land from the stock cell table (microcosm#1524,
:mod:`microcosm.build.uk_runtime.stock_cells`). The cell is the household's
assigned MSOA × its own council tax band, on the rule the area home values
(G8, method v3) key home values by: the cell is read where
``council_tax_band_observed`` holds and the (MSOA, band) cell holds
owner-occupied homes (private homes × owner share above zero). The lookup
runs last, on a frame whose weights are already solved, so no land row enters
the weight solve and a change to the land model reruns this lookup, not a
build.

Two values per household:

- **Central** (``main_residence_land_value``): the cell's land per home scaled
  to the household's own home value by the cell's land share,
  ``λ_cell × value``, with ``λ_cell = land per home ÷ mean value``. The share
  is a ratio, so it holds at whatever price basis the frame's home values
  carry, and since ``λ_cell`` lies in [0, 1] the land never exceeds the
  home's value: no cap binds.
- **Land at the rank** (``main_residence_land_value_at_rank``): the residual
  read at the household's value decile in its cell instead of over the
  cell's pooled means: ``λ_decile × value``, with ``λ_decile =
  max(0, decile value − κ × decile cost) ÷ decile value`` from the structure
  block's rank bins. The decile is ``floor(10 × rank)``, where ``rank`` is
  the household's keyed point in its cell as the area home values (G8)
  computed it (``main_residence_value_slice_point``), so the home value and
  its land are read at the same rank. The point is a rank in the cell only
  where G8 read the cell, so it is read on those rows alone. A decile with no
  sold home reads the nearest filled decile of the same cell (the lower one
  on a tie); a cell with no filled decile reads its central share. The
  deciles are those of the pool the cell reads its means from, and G8's knots
  those of the pool it reads its knots from; where the two pools differ, the
  same rank falls in two pools, and the summary counts those rows.

Who gets land from it:

- England and Wales owners (owned outright or with a mortgage) with a
  positive home value. Others take no main-home land from this module:
  renters and social tenants (their landlord's land is workstream 8's), owners
  without a home value, and every household outside England and Wales
  (Scotland is workstream 7; Northern Ireland follows scoping D11). Rows
  outside England and Wales are marked so that the engine's own fallback, not
  a zero, applies to them (:data:`COVERED_SOURCES`).
- An England and Wales owner whose cell G8 does not read takes its region's
  land share from the same table, the owner-occupied stock's land over its
  value across the region's cells, in the region of its MSOA (its own region
  where the table does not know the MSOA). Its source names G8's reason, the
  first that holds: its band is not observed (``region_band_not_observed``),
  the table has no (MSOA, band) cell (``region_cell_missing``), or the cell
  holds no owner-occupied home (``region_cell_without_owner_homes``). Its
  home value was read at a point in its constituency, not in a cell, so its
  rank is not read and land at the rank is the regional share too. The plan
  names the regional share, regenerated from the stock table, as the
  fallback for the inputs Microcosm does not build; the same share serves
  here.

Weighted land sums to the cell's land wherever the weights of the households
read at the cell reproduce the cell's owner-occupied count and their values
its mean value: weighted land is ``λ_cell`` × weighted value, so its gap from
the cell's land is the home values' gap from the cell's value, which the area
home values' own checks bound.

The module is pure: it takes the loaded value and structure blocks and a
frame, and names no resource or loader. The leaf that wires it into a build
loads them (``stock_cells.load_uk_stock_cells_value`` and
``load_uk_stock_cells_structure``), and, since the structure block is a
post-solve resource, that leaf joins the reviewed readers of
``test_uk_solve_scope.py``. It must never run inside the solve.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import pandas as pd

from microcosm.build import residual_land
from microcosm.build.uk_runtime.area_home_values import FRS_REGION_TO_KNOTS_REGION
from microcosm.build.uk_runtime.frs_area_draw_columns import (
    FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN,
)
from microcosm.build.uk_runtime.property_localisation import (
    SLICE_POINT_COLUMN,
    owner_mask,
)
from microcosm.build.uk_runtime.stock_cells import StockCellStructure, StockCellValues

__all__ = [
    "COVERED_SOURCES",
    "DEFAULT_COLUMNS",
    "LAND_AT_RANK_COLUMN",
    "LAND_COLUMN",
    "LAND_SHARE_COLUMN",
    "LandOverlay",
    "LandOverlayCells",
    "LandOverlaySummary",
    "METHOD_VERSION",
    "OUTPUT_COLUMNS",
    "OverlayColumns",
    "RANK_BIN_COLUMN",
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

METHOD_VERSION = "uk-household-land-overlay-v2"

#: The engine input the plan names, and the sidecar columns beside it.
LAND_COLUMN = "main_residence_land_value"
LAND_AT_RANK_COLUMN = "main_residence_land_value_at_rank"
SOURCE_COLUMN = "main_residence_land_source"
LAND_SHARE_COLUMN = "main_residence_land_share"
RANK_BIN_COLUMN = "main_residence_land_rank_bin"
OUTPUT_COLUMNS = (
    LAND_COLUMN,
    LAND_AT_RANK_COLUMN,
    SOURCE_COLUMN,
    LAND_SHARE_COLUMN,
    RANK_BIN_COLUMN,
)

#: Where each row's main-home land comes from: its (MSOA, band) cell, read
#: where the area home values (G8) read the cell; else its region's share, for
#: the first of G8's reasons that holds; else none.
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


@dataclass(frozen=True)
class OverlayColumns:
    """The frame's household columns the overlay reads."""

    tenure: str = "tenure_type"
    region: str = "region"
    msoa: str = "msoa_code"
    band: str = "council_tax_band"
    band_observed: str = FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN
    value: str = "main_residence_value"
    rank: str = SLICE_POINT_COLUMN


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
    private homes × owner share, which G8's key rule reads;
    ``rank_pool_differs`` marks the cells whose means (and so rank bins) and
    knots come from different pools, None when the value block does not say.
    """

    keys: pd.MultiIndex = field(repr=False)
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
    return LandOverlayCells(
        keys=pd.MultiIndex.from_arrays(
            [value.msoa.astype(str), value.band.astype(str)], names=("msoa", "band")
        ),
        owner_homes=owners,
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
    """Row counts the overlay records; no value or sum.

    All but ``rows_by_source`` count the rows read at their cell (source
    ``cell``). ``rank_bin_moved``: rows whose own decile held no sold home
    and read the nearest filled one. ``rank_cell_unbinned``: rows whose cell
    has no filled decile and read the central share at the rank too.
    ``rank_pool_differs``: rows whose cell reads its rank bins and its knots
    from different pools, so that their rank falls in two pools (None when
    the value block does not carry the pools' levels).
    ``flat_land_above_value``: rows whose cell's flat land per home exceeds
    their home value, the rows a flat lookup capped at the value would cap;
    the central share caps none.
    """

    rows_by_source: Mapping[str, int]
    rank_bin_moved: int
    rank_cell_unbinned: int
    rank_pool_differs: int | None
    flat_land_above_value: int
    kappa: float
    method: str = METHOD_VERSION


@dataclass(frozen=True)
class LandOverlay:
    """The overlay's columns, aligned to the frame's index, and its counts."""

    frame: pd.DataFrame
    summary: LandOverlaySummary


def _string_column(frame: pd.DataFrame, column: str) -> np.ndarray:
    return frame[column].astype("string").fillna("").to_numpy(dtype=object).astype(str)


def main_residence_land(
    households: pd.DataFrame,
    cells: LandOverlayCells,
    *,
    columns: OverlayColumns = DEFAULT_COLUMNS,
) -> LandOverlay:
    """Each household's main-home land, central and at the rank.

    ``households`` holds one row per household (clone), with the columns
    ``columns`` names. Every row is computed from its own columns and the
    cells alone, so the result does not depend on the row order. The rank is
    read only on rows read at their cell, where it must lie in [0, 1]; on
    every other row it is G8's point in the constituency, or none, and is
    not read.
    """

    needed = [
        columns.tenure,
        columns.region,
        columns.msoa,
        columns.band,
        columns.band_observed,
        columns.value,
        columns.rank,
    ]
    missing = [name for name in needed if name not in households.columns]
    if missing:
        raise ValueError(f"The household land overlay needs the columns {missing}.")
    rows = len(households)
    home_value = households[columns.value].to_numpy(dtype=float)
    if not np.all(np.isfinite(home_value)):
        raise ValueError(f"{columns.value} has a gap or an infinite value.")
    observed_column = households[columns.band_observed]
    if (
        not pd.api.types.is_bool_dtype(observed_column.dtype)
        or observed_column.isna().any()
    ):
        raise ValueError(f"{columns.band_observed} must be a complete boolean column.")
    observed = observed_column.to_numpy(dtype=bool)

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

    # G8's key rule (area home values v3): the cell where the band is
    # observed and the cell holds owner-occupied homes, else the first reason
    # that holds, the band's taking precedence.
    msoa = _string_column(households, columns.msoa)
    band = _string_column(households, columns.band)
    position = cells.keys.get_indexer(pd.MultiIndex.from_arrays([msoa, band]))
    present = position >= 0
    owner_homes = np.zeros(rows)
    owner_homes[present] = cells.owner_homes[position[present]]
    key = np.full(rows, SOURCE_CELL, dtype=object)
    key[~present] = SOURCE_CELL_MISSING
    key[present & ~(owner_homes > 0)] = SOURCE_CELL_WITHOUT_OWNER_HOMES
    key[~observed] = SOURCE_BAND_NOT_OBSERVED
    source[looked_up] = key[looked_up]
    matched = looked_up & (key == SOURCE_CELL)
    fallback = looked_up & (key != SOURCE_CELL)

    share = np.zeros(rows)
    at_rank = np.zeros(rows)
    rank_bin = np.full(rows, -1, dtype=np.int64)

    cell = position[matched]
    share[matched] = cells.land_share[cell]
    rank = households[columns.rank].to_numpy(dtype=float)[matched]
    if not np.all(np.isfinite(rank) & (rank >= 0.0) & (rank <= 1.0)):
        raise ValueError(
            f"{columns.rank} must lie in [0, 1] on every row read at its cell: "
            "it is the area home values' keyed point in the cell."
        )
    bins = cells.rank_bins
    own_bin = np.minimum((rank * bins).astype(np.int64), bins - 1)
    read_bin = cells.nearest_filled_bin[cell, own_bin]
    unbinned = read_bin < 0
    rank_share = np.where(
        unbinned,
        cells.land_share[cell],
        cells.land_share_by_rank_bin[cell, np.maximum(read_bin, 0)],
    )
    at_rank[matched] = rank_share
    rank_bin[matched] = np.where(unbinned, -1, read_bin)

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
        regional = np.array(
            [cells.region_land_share[code] for code in fallback_region], dtype=float
        )
        share[fallback] = regional
        at_rank[fallback] = regional

    land = np.where(looked_up, share * home_value, 0.0)
    land_at_rank = np.where(looked_up, at_rank * home_value, 0.0)
    frame = pd.DataFrame(
        {
            LAND_COLUMN: land,
            LAND_AT_RANK_COLUMN: land_at_rank,
            SOURCE_COLUMN: pd.Categorical(source, categories=SOURCES),
            LAND_SHARE_COLUMN: np.where(looked_up, share, 0.0),
            RANK_BIN_COLUMN: rank_bin,
        },
        index=households.index,
    )
    counts = pd.Series(source).value_counts()
    summary = LandOverlaySummary(
        rows_by_source=MappingProxyType(
            {name: int(counts.get(name, 0)) for name in SOURCES}
        ),
        rank_bin_moved=int(np.sum(~unbinned & (read_bin != own_bin))),
        rank_cell_unbinned=int(np.sum(unbinned)),
        rank_pool_differs=None
        if cells.rank_pool_differs is None
        else int(np.sum(cells.rank_pool_differs[cell])),
        flat_land_above_value=int(
            np.sum(cells.land_per_home[cell] > home_value[matched])
        ),
        kappa=cells.kappa,
    )
    return LandOverlay(frame=frame, summary=summary)
