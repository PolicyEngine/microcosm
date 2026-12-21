"""The household land leaf of the dense UK build (microcosm#1521).

After the weight solve and before the release boundary, the leaf gives each
household's main home a land value. It loads the stock cell table's value
and structure blocks, calls the household land overlay
(:mod:`~microcosm.build.uk_runtime.household_land_overlay`) on the household
frame, and writes the overlay's central value as ``main_residence_land_value``,
with ``main_residence_land_value_supplied`` beside it.
The variants (land at the share, land at the rank, land at κ = 1, the source
and the share) go to a sidecar keyed by household id. The leaf holds no land
rule, cap or key rule of its own. Each is the overlay's, so a change to the overlay changes the
leaf's output and nothing here.

The leaf changes no weight. It owns two columns, which no node before the
export reads, and it is no ancestor of the calibrated gates. So a change to
the land model reruns the leaf and the export and reuses the solve. Land is
never a weight target: no ``ons_land`` row binds weights (María's ruling of
2026-12-15).

A household the overlay does not cover (outside England and Wales; see
:data:`~.household_land_overlay.COVERED_SOURCES`) takes
:data:`UNCOVERED_LAND_VALUE`, 0, in the column and in the sidecar's land
variants. The release's second column, :data:`SUPPLIED_COLUMN`, is False for
it and True for every covered household, so a covered zero (a renter, or an
owner with no home value) stays apart from a household with no value. A sum
of the land column is then the covered households' land, and an uprating
keeps a zero at zero (María's ruling of 16 December 2026, on Vahid's review).
The engine keeps its own fallback where the flag is False.

The seat comparison is a report, and it never blocks the build or its
publication. It compares owners' main-home land by 2024 constituency with the
stock table's owner-occupied land by constituency (the value block's seat
shares × private homes × owner share × land per home), by rank correlation
and largest share ratio (:mod:`microcosm.build.area_comparison`). It reads
only seats that at least :data:`~.receipt_counts.UK_DISCLOSURE_FLOOR`
distinct source households carry, counted over every row in the seat, as its
total sums them. Both sides are at the value block's prices: the spine
returns each England and Wales owner's home value to the knot it was read off
(``was_wealth``, ``regional_property_uprating`` and
``high_value_home_support``; microcosm#931). Its thresholds are
:data:`SEAT_COMPARISON_THRESHOLDS`, stated before the run.

The report carries the overlay's summary whole. Its own counts are taken as
the summary's are: distinct source households among geographic clone 0's
rows of positive weight, through :mod:`~.receipt_counts`, so a count does not
grow with the clone count. The report records no household's value, no
minimum and no maximum. The sidecar holds one row per household, as the
dataset does, so it never leaves the build's run folder: the staged bundle
carries only the outputs the candidate manifest registers, and the release
assembler copies named files only.

The dense line composes the leaf on its population, which must carry the
area home values' keyed point (``main_residence_value_slice_point``, which
the WAS stage writes). A population without it is refused when the graph is
composed, unless the request allows a build without the leaf
(``--allow-no-household-land``, which the test stand-ins pass), so no dense
build exports without its land columns unnoticed. The national line does not
compose the leaf. Everything else the leaf can refuse from its inputs alone
it refuses at the same point, before any node runs: a missing column (every
column the overlay names but the clone index, which a one-clone spine
lacks), a band flag that is not boolean, and stock blocks that do not align.
"""

from __future__ import annotations

import functools
import math
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, replace

import numpy as np
import pandas as pd

from microcosm.frame.concepts import SOURCE_HOUSEHOLD_ID_COLUMN
from microcosm.graph import (
    ArtifactOutput,
    ArtifactType,
    Capabilities,
    Determinism,
    Graph,
    KernelBase,
    KernelContext,
    KernelRegistry,
    KernelResult,
    Node,
    Numeric,
    Owned,
    SeedSource,
    Slice,
    source_hash,
)
from microcosm.graph import canonical as graph_canonical
from microcosm.graph.canonical import canonical_json

from .. import (
    area_comparison,
    cell_pooling,
    derived_resource,
    residual_land,
    source_lineage,
    weighted_quantiles,
)
from ..area_comparison import AreaComparisonThresholds, compare_area_totals
from . import (
    area_home_values,
    frs_area_draw_columns,
    household_land_overlay,
    household_lineage,
    national_frame,
    property_localisation,
    receipt_counts,
    rowwise_geography,
    stock_cell_declarations,
    stock_cells,
    tenure_constants,
)
from .graph_population import population_columns
from .household_land_overlay import (
    COVERED_SOURCES,
    DEFAULT_COLUMNS,
    LAND_AT_RANK_COLUMN,
    LAND_AT_SHARE_COLUMN,
    LAND_BEFORE_CAP_COLUMN,
    LAND_COLUMN,
    LAND_SHARE_COLUMN,
    RANK_BIN_COLUMN,
    REGION_SOURCES,
    SOURCE_CELL,
    SOURCE_COLUMN,
    LandOverlay,
    LandOverlayCells,
    LandOverlaySummary,
    OverlayColumns,
    main_residence_land,
    overlay_cells,
)
from .national_frame import UK_NATIONAL_SCHEMA
from .receipt_counts import (
    UK_COUNTED_AMONG_CLONE_ZERO,
    UK_DISCLOSURE_FLOOR,
    distinct_carriers,
    distinct_count,
    rounded_count,
    source_household_ids,
    split_share,
)
from .stock_cells import (
    StockCellStructure,
    StockCellValues,
    load_uk_stock_cells_structure,
    load_uk_stock_cells_value,
)

__all__ = [
    "HouseholdLand",
    "HouseholdLandBlocks",
    "KERNEL_REF",
    "LAND_AT_KAPPA_1_COLUMN",
    "METHOD_VERSION",
    "NODE_ID",
    "OPTIONAL_OVERLAY_FIELDS",
    "REPORT_TYPE",
    "SEAT_COLUMN",
    "SEAT_COMPARISON_THRESHOLDS",
    "SIDECAR_COLUMNS",
    "SIDECAR_TYPE",
    "UKHouseholdLandKernel",
    "SUPPLIED_COLUMN",
    "UNCOVERED_LAND_VALUE",
    "VARIANT_KAPPA",
    "add_uk_household_land_leaf",
    "household_land",
    "household_land_input_columns",
    "household_land_optional_columns",
    "packaged_household_land_blocks",
    "register_uk_household_land_kernel",
    "uk_household_land_applies",
]

METHOD_VERSION = "uk-household-land-leaf-v1"
NODE_ID = "uk.full.household_land"
KERNEL_REF = "uk.full-household-land@1"

#: The land value of a household the overlay does not cover, in the release
#: column and the sidecar's variants: 0, so a sum of the column or an uprating
#: of it stays the covered households' land (María's ruling of 16 December
#: 2026). :data:`SUPPLIED_COLUMN` tells it from a covered zero.
UNCOVERED_LAND_VALUE = 0.0
#: The release's flag: True where the overlay gives the household a land
#: value (a covered zero among them), False outside England and Wales.
SUPPLIED_COLUMN = "main_residence_land_value_supplied"
#: The sidecar's second cost level: TPA's own costs (κ = 1).
VARIANT_KAPPA = 1.0
LAND_AT_KAPPA_1_COLUMN = "main_residence_land_value_kappa_1"
#: The sidecar's columns beside its key, ``household_id``.
SIDECAR_COLUMNS = (
    LAND_AT_SHARE_COLUMN,
    LAND_AT_RANK_COLUMN,
    LAND_AT_KAPPA_1_COLUMN,
    SOURCE_COLUMN,
    LAND_SHARE_COLUMN,
    RANK_BIN_COLUMN,
)
#: The fields of :class:`~.household_land_overlay.OverlayColumns` a
#: population may lack: without the clone index every row is geographic clone
#: 0's (a one-clone spine), as the overlay and G8 read it. The overlay needs
#: every other column it names.
OPTIONAL_OVERLAY_FIELDS = frozenset({"clone"})
#: The household's 2024 constituency, the stock table's seat system.
SEAT_COLUMN = "constituency_code"
#: The seat comparison's thresholds, stated before the run. None measures
#: and judges nothing: María fixes them before dense build 2 (microcosm#2123).
SEAT_COMPARISON_THRESHOLDS = AreaComparisonThresholds(
    min_rank_correlation=None, max_share_ratio=None
)
#: The cap shares the report reads the overlay at, the central one among
#: them. At each it gives the households the cap binds on, the share of land
#: the cap removes and the part of that in :data:`LOW_BANDS` (the second
#: review of microcosm#2115).
CAP_SWEEP_SHARES = (0.8, 0.9, 1.0)
#: The council tax bands of the cheapest homes. The part of the cap's effect
#: that falls in them tells whether the stock table or the cap sets the land
#: of a cheap home.
LOW_BANDS = ("A", "B")

SIDECAR_TYPE = ArtifactType("microcosm.uk.household-land-sidecar", 1)
REPORT_TYPE = ArtifactType("microcosm.uk.household-land-report", 1)

_HOUSEHOLD = "household"
_HOUSEHOLD_ID = UK_NATIONAL_SCHEMA.entity_id_column(_HOUSEHOLD)
_BOOL_TOKENS = frozenset({"bool", "boolean"})


@dataclass(frozen=True)
class HouseholdLandBlocks:
    """The stock cell table's value and structure blocks."""

    value: StockCellValues
    structure: StockCellStructure


@functools.cache
def packaged_household_land_blocks() -> HouseholdLandBlocks:
    """The packaged blocks, loaded once per process."""

    value = load_uk_stock_cells_value()
    return HouseholdLandBlocks(value, load_uk_stock_cells_structure(value=value))


def household_land_input_columns(
    columns: OverlayColumns = DEFAULT_COLUMNS,
) -> tuple[str, ...]:
    """The household columns the leaf needs beside the household id.

    They are every column ``columns`` names but the optional ones
    (:data:`OPTIONAL_OVERLAY_FIELDS`), so a column the overlay's key comes to
    read is needed here and checked at composition with no change to the
    leaf, and the seat and source household id, which the report reads.
    """

    named = {
        getattr(columns, field.name)
        for field in fields(columns)
        if field.name not in OPTIONAL_OVERLAY_FIELDS
    }
    return tuple(sorted(named | {SEAT_COLUMN, SOURCE_HOUSEHOLD_ID_COLUMN}))


def household_land_optional_columns(
    columns: OverlayColumns = DEFAULT_COLUMNS,
) -> tuple[str, ...]:
    """The household columns the leaf reads where the population carries
    them: the clone index, by which the counts take clone 0's rows."""

    return tuple(sorted({getattr(columns, name) for name in OPTIONAL_OVERLAY_FIELDS}))


def uk_household_land_applies(
    columns: Mapping[tuple[str, str], str],
    overlay_columns: OverlayColumns = DEFAULT_COLUMNS,
) -> bool:
    """Whether a population carries the area home values' keyed point.

    The overlay reads land at the rank only at that point, so a population
    without it (a spine with no WAS stage) has no main-home land to look up.
    """

    return (_HOUSEHOLD, overlay_columns.rank) in columns


def _check_inputs(
    columns: Mapping[tuple[str, str], str], overlay_columns: OverlayColumns
) -> None:
    missing = [
        name
        for name in household_land_input_columns(overlay_columns)
        if (_HOUSEHOLD, name) not in columns
    ]
    if missing:
        raise ValueError(
            "The household land leaf reads household columns the population "
            f"does not carry: {missing}."
        )
    token = columns[(_HOUSEHOLD, overlay_columns.band_observed)]
    if token not in _BOOL_TOKENS:
        raise ValueError(
            f"household.{overlay_columns.band_observed} is {token!r}; the household "
            "land overlay reads it as a boolean."
        )


def _seat_land(value: StockCellValues, cells: LandOverlayCells) -> dict[str, float]:
    """The stock table's owner-occupied land by seat: each cell's owner homes
    × land per home, split by the value block's seat shares."""

    land = cells.owner_homes * cells.land_per_home
    totals = pd.Series(value.seat_shares * land[value.seat_rows]).groupby(
        np.asarray(value.seat_codes).astype(str)
    )
    return {str(code): float(total) for code, total in totals.sum().items()}


def add_uk_household_land_leaf(
    graph: Graph,
    *,
    population: str,
    columns: Mapping[tuple[str, str], str] | None = None,
    blocks: HouseholdLandBlocks | None = None,
    thresholds: AreaComparisonThresholds = SEAT_COMPARISON_THRESHOLDS,
    required: bool = True,
) -> Graph:
    """Append the leaf to ``population``.

    A population without the area home values' keyed point is refused
    (microcosm#1521): it has no main-home land to look up, and without the
    refusal its export would carry no land columns and pass every gate,
    since the columns are allowed extra ones. Only ``required=False`` (the
    dense line's ``--allow-no-household-land``) returns ``graph`` unchanged
    for it.

    The static refusals run here, before any node runs: the keyed point, the
    columns the leaf reads, the band flag's type, and both stock blocks
    through the overlay's own checks at the block's cost level and at
    :data:`VARIANT_KAPPA`. The node's parameters bind the blocks' digests, so
    a new block re-keys the leaf, and the export after it, and no node of the
    solve.
    """

    if columns is None:
        columns = population_columns(graph, population)
    if not uk_household_land_applies(columns):
        if not required:
            return graph
        raise ValueError(
            f"Population {population!r} has no "
            f"{_HOUSEHOLD}.{DEFAULT_COLUMNS.rank}, the area home values' keyed "
            "point, so the household land leaf cannot run and the export would "
            f"carry neither {_HOUSEHOLD}.{LAND_COLUMN} nor "
            f"{_HOUSEHOLD}.{SUPPLIED_COLUMN} (microcosm#1521). The WAS "
            "stage writes the point; a dense request whose spine has no WAS "
            "stage builds without the leaf only with --allow-no-household-land."
        )
    _check_inputs(columns, DEFAULT_COLUMNS)
    blocks = packaged_household_land_blocks() if blocks is None else blocks
    cells = overlay_cells(blocks.value, blocks.structure)
    overlay_cells(blocks.value, blocks.structure, kappa=VARIANT_KAPPA)
    _seat_land(blocks.value, cells)
    read = {
        *household_land_input_columns(DEFAULT_COLUMNS),
        *(
            name
            for name in household_land_optional_columns(DEFAULT_COLUMNS)
            if (_HOUSEHOLD, name) in columns
        ),
    }
    node = Node(
        id=NODE_ID,
        kernel=KERNEL_REF,
        population=population,
        inputs=(Slice(_HOUSEHOLD, tuple(sorted(read))),),
        outputs=(
            Owned(_HOUSEHOLD, LAND_COLUMN, "float64"),
            Owned(_HOUSEHOLD, SUPPLIED_COLUMN, "bool"),
        ),
        params={
            "value_block_sha256": blocks.value.digest,
            "structure_block_sha256": blocks.structure.digest,
            "variant_kappa": VARIANT_KAPPA,
            "uncovered_land_value": UNCOVERED_LAND_VALUE,
            "disclosure_floor": UK_DISCLOSURE_FLOOR,
            "min_rank_correlation": thresholds.min_rank_correlation,
            "max_share_ratio": thresholds.max_share_ratio,
        },
        artifact_outputs=(
            ArtifactOutput("sidecar", SIDECAR_TYPE),
            ArtifactOutput("report", REPORT_TYPE),
        ),
        description=(
            "Look up the land under each household's main home on the solved "
            "frame (microcosm#1521), with its variants in a sidecar and a "
            "report-only seat comparison."
        ),
    )
    return replace(graph, nodes=(*graph.nodes, node))


@dataclass(frozen=True)
class HouseholdLand:
    """The leaf's two columns, aligned to the households' index, and its
    payloads."""

    land: pd.Series
    supplied: pd.Series
    sidecar: dict[str, object]
    report: dict[str, object]


def _payload_floats(values: np.ndarray) -> list[float]:
    return [float(value) for value in np.asarray(values, dtype=float)]


def _summary_payload(summary: LandOverlaySummary) -> dict[str, object]:
    """Every field of the overlay's summary, so a field it gains reaches the
    report with no change here."""

    payload: dict[str, object] = {}
    for field in fields(summary):
        value = getattr(summary, field.name)
        payload[field.name] = dict(value) if isinstance(value, Mapping) else value
    return payload


def _split(
    weights: np.ndarray,
    values: np.ndarray,
    rows: np.ndarray,
    inside: np.ndarray,
    sources: np.ndarray,
) -> float | str | None:
    """The weighted share of ``values`` over ``rows`` that the ``inside``
    rows carry, to four decimals, as ``receipt_counts.split_share`` gives it:
    "<3" where one or two source households carry either side. None where
    the rows carry nothing. The carriers are the rows of positive weight and
    positive value, counted in distinct source households."""

    carrying = rows & (weights > 0) & (values > 0)
    total = math.fsum(weights[carrying] * values[carrying])
    if not total > 0:
        return None
    within = carrying & inside
    return split_share(
        round(math.fsum(weights[within] * values[within]) / total, 4),
        distinct_count(sources, within, weights),
        distinct_count(sources, carrying & ~inside, weights),
    )


def _readings(
    frame: pd.DataFrame,
    cells: LandOverlayCells,
    central: LandOverlay,
    *,
    weights: np.ndarray,
    land: np.ndarray,
    counted: np.ndarray,
    sources: np.ndarray,
) -> dict[str, object]:
    """The cap and the fallback rows, read for dense build 2 (the second
    review of microcosm#2115). Report-only: neither reading judges anything.

    The cap: at each of :data:`CAP_SWEEP_SHARES`, the overlay's own count of
    the households the cap binds on and share of land it removes, and the
    weighted share of that removed land in :data:`LOW_BANDS`. The fallback:
    among the owners the overlay gives land, the weighted share of their land
    and of them on rows read at their region's share. Each is counted among
    clone 0's rows (``counted``), as the summary counts.
    """

    band = frame[DEFAULT_COLUMNS.band].astype("string").fillna("")
    low_band = np.isin(band.to_numpy(dtype=object).astype(str), LOW_BANDS)
    runs = {central.summary.land_cap_share: central}
    sweep = []
    for share in CAP_SWEEP_SHARES:
        run = runs.get(share)
        if run is None:
            run = main_residence_land(
                frame, cells, weights=weights, land_cap_share=share, at_rank=False
            )
        removed = run.frame[LAND_BEFORE_CAP_COLUMN].to_numpy(dtype=float)
        removed = removed - run.frame[LAND_COLUMN].to_numpy(dtype=float)
        sweep.append(
            {
                "land_cap_share": run.summary.land_cap_share,
                "sources_capped": run.summary.sources_capped,
                "capped_land_share": run.summary.capped_land_share,
                "removed_land_share_in_low_bands": _split(
                    weights, removed, counted, low_band, sources
                ),
            }
        )
    source = central.frame[SOURCE_COLUMN].astype(str).to_numpy()
    owner = np.isin(source, [SOURCE_CELL, *REGION_SOURCES])
    fallback = np.isin(source, list(REGION_SOURCES))
    return {
        "cap": {
            "band_column": DEFAULT_COLUMNS.band,
            "low_bands": list(LOW_BANDS),
            "removed_land_share_in_low_bands": (
                "the weighted share of the land the cap removes that falls in "
                "the low bands"
            ),
            "by_land_cap_share": sweep,
        },
        "fallback": {
            "sources": list(REGION_SOURCES),
            "of": (
                "the owners the overlay gives land: rows read at their cell or "
                "at their region's share"
            ),
            "land_share": _split(weights, land, counted & owner, fallback, sources),
            "owner_share": _split(
                weights, np.ones(len(land)), counted & owner, fallback, sources
            ),
        },
    }


def household_land(
    households: pd.DataFrame,
    weights: np.ndarray,
    blocks: HouseholdLandBlocks,
    *,
    thresholds: AreaComparisonThresholds = SEAT_COMPARISON_THRESHOLDS,
    floor: int = UK_DISCLOSURE_FLOOR,
) -> HouseholdLand:
    """The leaf on one household table: its two columns, sidecar and report.

    ``households`` holds the household id and the columns
    :func:`household_land_input_columns` names, one row per household, and
    the optional ones where the population carries them; ``weights`` are the
    solved household weights in its row order, which the overlay's summary
    and the report's counts read.
    """

    weights = np.asarray(weights, dtype=float)
    if len(weights) != len(households):
        raise ValueError("The weights do not align with the households.")
    ids = households[_HOUSEHOLD_ID].to_numpy()
    if pd.Index(ids).has_duplicates:
        raise ValueError("A household id repeats; the sidecar is keyed by it.")
    frame = households.set_index(pd.Index(ids, name=_HOUSEHOLD_ID))
    cells = overlay_cells(blocks.value, blocks.structure)
    central = main_residence_land(frame, cells, weights=weights)
    variant = main_residence_land(
        frame,
        overlay_cells(blocks.value, blocks.structure, kappa=VARIANT_KAPPA),
        weights=weights,
        at_rank=False,
    )
    summary = central.summary
    source = central.frame[SOURCE_COLUMN].astype(str).to_numpy()
    covered = np.isin(source, sorted(COVERED_SOURCES))

    def released(values: pd.Series) -> np.ndarray:
        return np.where(covered, values.to_numpy(dtype=float), UNCOVERED_LAND_VALUE)

    land = released(central.frame[LAND_COLUMN])
    sidecar = {
        "schema_version": 1,
        "kind": "uk_household_land_sidecar",
        "method": METHOD_VERSION,
        "overlay_method": summary.method,
        "key": _HOUSEHOLD_ID,
        "columns": [_HOUSEHOLD_ID, *SIDECAR_COLUMNS],
        "kappa": float(cells.kappa),
        "variant_kappa": VARIANT_KAPPA,
        "land_cap_share": summary.land_cap_share,
        "uncovered_land_value": UNCOVERED_LAND_VALUE,
        _HOUSEHOLD_ID: [int(value) for value in ids],
        LAND_AT_SHARE_COLUMN: _payload_floats(
            released(central.frame[LAND_AT_SHARE_COLUMN])
        ),
        LAND_AT_RANK_COLUMN: _payload_floats(
            released(central.frame[LAND_AT_RANK_COLUMN])
        ),
        LAND_AT_KAPPA_1_COLUMN: _payload_floats(released(variant.frame[LAND_COLUMN])),
        SOURCE_COLUMN: source.tolist(),
        LAND_SHARE_COLUMN: _payload_floats(central.frame[LAND_SHARE_COLUMN]),
        RANK_BIN_COLUMN: [int(value) for value in central.frame[RANK_BIN_COLUMN]],
    }

    sources = source_household_ids(households, stage=NODE_ID)
    # The report's own counts are taken as the overlay's summary takes its:
    # among geographic clone 0's rows, so none grows with the clone count.
    counted = area_home_values.clone_zero_rows(households)
    seat = households[SEAT_COLUMN].astype("string").fillna("").str.strip()
    seat = seat.to_numpy(dtype=object)
    carrying = covered & (land > 0) & (weights > 0)
    seated = carrying & (seat != "")
    observed = pd.Series(weights[seated] * land[seated]).groupby(seat[seated]).sum()
    carriers = (
        pd.Series(sources[seated])
        .groupby(seat[seated])
        .agg(lambda keys: distinct_carriers(keys.tolist()))
    )
    comparison = compare_area_totals(
        {str(code): float(total) for code, total in observed.items()},
        _seat_land(blocks.value, cells),
        carriers={str(code): int(count) for code, count in carriers.items()},
        floor=floor,
        thresholds=thresholds,
    )
    report = {
        "schema_version": 1,
        "kind": "uk_household_land_report",
        "method": METHOD_VERSION,
        "line": "dense",
        "variant_kappa": VARIANT_KAPPA,
        "uncovered_land_value": UNCOVERED_LAND_VALUE,
        "supplied_column": SUPPLIED_COLUMN,
        "counted_in": "distinct_source_households",
        "counted_among": UK_COUNTED_AMONG_CLONE_ZERO,
        "disclosure_floor": int(floor),
        "overlay_summary": _summary_payload(summary),
        "covered_households": rounded_count(
            distinct_count(sources, counted & covered, weights)
        ),
        "households_with_land": rounded_count(
            distinct_count(sources, counted & carrying, weights)
        ),
        "households_with_land_without_seat": rounded_count(
            distinct_count(sources, counted & carrying & (seat == ""), weights)
        ),
        "seat_comparison": {
            "seat_column": SEAT_COLUMN,
            "observed": "weighted main-home land of the households with land",
            "expected": (
                "stock cells' owner homes × land per home, by the value block's "
                "seat shares"
            ),
            "price_basis": (
                "the value block's prices on both sides: the spine returns each "
                "England and Wales owner's home value to the knot it was read off"
            ),
            "carriers_counted_among": "every_row_in_the_seat",
            **comparison.to_payload(),
        },
        "stock_cells": {
            "value_block_sha256": blocks.value.digest,
            "structure_block_sha256": blocks.structure.digest,
        },
        "readings": _readings(
            frame,
            cells,
            central,
            weights=weights,
            land=land,
            counted=counted,
            sources=sources,
        ),
    }
    return HouseholdLand(
        land=pd.Series(land, index=frame.index, name=LAND_COLUMN, dtype="float64"),
        supplied=pd.Series(
            covered, index=frame.index, name=SUPPLIED_COLUMN, dtype=bool
        ),
        sidecar=sidecar,
        report=report,
    )


class UKHouseholdLandKernel(KernelBase):
    """The leaf's kernel: the overlay on the solved household table."""

    ref = KERNEL_REF
    capabilities = Capabilities(
        Determinism.DETERMINISTIC, numeric=Numeric.BITWISE, seed_source=SeedSource.NONE
    )

    def __init__(self, blocks: Callable[[], HouseholdLandBlocks] | None = None) -> None:
        self._blocks = packaged_household_land_blocks if blocks is None else blocks

    def implementation_hash(self) -> str:
        # The blocks' bytes enter the key through the node's digests. Every
        # module the kernel computes through enters here, as test_uk_graph's
        # kernel rule holds (microcosm#931): the blocks' loaders (stock_cells,
        # whose loader checks the knots, digests the block and checks each
        # cell's pooling levels against the ladder stock_cell_declarations
        # declares through cell_pooling), the overlay and G8's key, the
        # counts' copy lineage on the national schema, the comparison and
        # the artifacts' canonical JSON.
        return source_hash(
            sys.modules[__name__],
            household_land_overlay,
            area_home_values,
            frs_area_draw_columns,
            property_localisation,
            rowwise_geography,
            tenure_constants,
            stock_cells,
            stock_cell_declarations,
            cell_pooling,
            weighted_quantiles,
            derived_resource,
            receipt_counts,
            source_lineage,
            household_lineage,
            national_frame,
            residual_land,
            area_comparison,
            graph_canonical,
        )

    def run(self, context: KernelContext) -> KernelResult:
        blocks = self._blocks()
        params = context.params
        if (blocks.value.digest, blocks.structure.digest) != (
            params["value_block_sha256"],
            params["structure_block_sha256"],
        ):
            raise ValueError(
                "The stock cell blocks differ from the ones the household land "
                "leaf was composed on."
            )
        table = context.tables[_HOUSEHOLD]
        households = pd.DataFrame(
            {column: table[column].copy(deep=True) for column in table.columns}
        )
        result = household_land(
            households,
            context.weights[_HOUSEHOLD].values,
            blocks,
            thresholds=AreaComparisonThresholds(
                min_rank_correlation=params["min_rank_correlation"],
                max_share_ratio=params["max_share_ratio"],
            ),
            floor=int(params["disclosure_floor"]),
        )
        index = pd.Index(result.land.index.to_numpy(copy=True), name=_HOUSEHOLD_ID)
        columns = {
            (_HOUSEHOLD, LAND_COLUMN): pd.Series(
                result.land.to_numpy(copy=True),
                index=index,
                name=LAND_COLUMN,
                dtype="float64",
            ),
            (_HOUSEHOLD, SUPPLIED_COLUMN): pd.Series(
                result.supplied.to_numpy(copy=True),
                index=index.copy(),
                name=SUPPLIED_COLUMN,
                dtype=bool,
            ),
        }
        return KernelResult(
            columns=columns,
            artifacts={
                "sidecar": canonical_json(result.sidecar),
                "report": canonical_json(result.report),
            },
            receipt={
                "method": METHOD_VERSION,
                "seat_comparison": result.report["seat_comparison"]["status"],
                "report_only": True,
            },
        )


def register_uk_household_land_kernel(
    registry: KernelRegistry,
    *,
    blocks: Callable[[], HouseholdLandBlocks] | None = None,
) -> None:
    registry.register(UKHouseholdLandKernel(blocks))
