"""The WAS chain's home values off each owner's (MSOA, council tax band) cell, G8.

Form F (C-15), method ``uk-spine-area-home-values-v3`` (microcosm#1521, on
the key agreed on PolicyEngine/uk-land-value-tax#20). After segment 2 of the
WAS chain, each England and Wales owner with a positive drawn main residence
``v2`` reads a home value off its key's knots at a keyed point inside its
weighted slice of its rank group and geographic clone, divided by the factor
``regional_property_uprating``
computes on geographic clone 0's ``v2``; that stage, declaring the kept
``v2`` (``main_residence_value_rank_basis``) its denominator, returns it to
the value read to one rounding, and a home read at its knots' cap to the cap
or below. A region without a factor keeps the value read, as that stage
leaves it.

The key is the household's cell of the stock table's value block
(``stock_cells_value.json``, calendar-2024 prices, microcosm#1524): its
assigned ``msoa_code`` and its ``council_tax_band``, using the
survey's observed band on FRS rows and the housing shell's draw on SPI rows.
The owner reads its cell's knots at a point inside its slice of the owners
that read a cell in its region, IMD decile and band in its clone: the cell
the area draw draws its area in, so the point does not depend on the MSOA
drawn (María's review of microcosm#2117). An owner without a usable band, a matching
cell or any owner-occupied homes in the cell (``private_count`` times
``owner_share_of_private`` is zero) falls back to method v2: its assigned constituency's knots
(``high_value_home_value_knots.json``) at a point inside its slice of every
England and Wales owner of its constituency and clone. The evidence counts
which source each owner read, by source and fallback reason; no release
column records it.

Every other row keeps ``v2`` bit for bit, and the release boundary drops the
kept columns. Ties and slice points draw on household-id keys over a fixed
stream with seed source NONE (C-43), so geographic clone 0's values are the
one-clone frame's, to rounding. The evidence counts clone 0's distinct true
sources, rounded or banded, with no value, sum or factor (C-16, C-44); the
module's own refusals name columns and declared constants only. It reads the
areas the spine assigns, the observed or drawn council tax band and the root's
IMD decile. The
packaged WAS stage declares it, and the regional property uprating the kept
draw as its denominator (:func:`area_home_values_declared`), in place of the
retired ``regional_home_values`` stage (microcosm#931).
"""

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib.resources import files
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.uk_runtime.frs_area_draw_columns import (
    FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN,
    FRS_IMD_DECILE_COLUMN,
    FRS_IMD_DECILE_UNOBSERVED,
)
from microcosm.build.uk_runtime.geographic_clones import (
    geographic_clone_count,
    ladder_clone_index_column,
)
from microcosm.build.uk_runtime.household_lineage import UK_COPY_LINEAGE
from microcosm.build.uk_runtime.property_localisation import (
    RANK_BASIS_COLUMN,
    SLICE_POINT_COLUMN,
    ValueKnots,
    _england_wales,
    load_value_knots,
    localise_main_residence_values,
    owner_mask,
    owner_slice_uniforms,
)
from microcosm.build.uk_runtime.receipt_counts import (
    UK_COUNTED_AMONG_CLONE_ZERO,
    distinct_count,
    floored_share,
    rounded_count,
    source_household_ids,
    support_band,
)
from microcosm.build.uk_runtime.regional_uprating import (
    UK_REGIONAL_LAND_VALUES_RESOURCE,
    regional_reference_factors,
)
from microcosm.build.uk_runtime.rowwise_geography import (
    AREA_TYPE_TO_CROSSWALK_COLUMN,
    FRS_REGION_TO_REGION_CODE,
)
from microcosm.build.uk_runtime.stock_cells import (
    STOCK_CELL_RESOURCES,
    StockCellValues,
    load_uk_stock_cells_value,
)
from microcosm.frame import Frame

__all__ = [
    "AREA_HOME_VALUES_EXEMPT_COLUMNS",
    "AREA_HOME_VALUES_INPUTS",
    "AREA_HOME_VALUES_OPERATION_KIND",
    "AREA_HOME_VALUES_REREAD_INPUTS",
    "AREA_HOME_VALUES_REREAD_REWRITES",
    "AREA_HOME_VALUES_STREAM",
    "BAND_COLUMN",
    "BAND_OBSERVED_COLUMN",
    "CELLS_ARTIFACT_ROLE",
    "CELLS_LEVEL",
    "CELLS_RESOURCE",
    "CELL_RANK_BASIS",
    "DECILE_COLUMN",
    "FRS_REGION_TO_KNOTS_REGION",
    "HOME_VALUE_SOURCES",
    "KNOTS_ARTIFACT_ROLE",
    "KNOTS_LEVEL",
    "KNOTS_RESOURCE",
    "METHOD_VERSION",
    "MSOA_COLUMN",
    "REGIONAL_REFERENCE_ARTIFACT_ROLE",
    "SUPPORT_CHANNEL_COLUMN",
    "UKAreaHomeValues",
    "UKAreaHomeValuesLocaliser",
    "UKAreaHomeValuesReread",
    "UKAreaHomeValuesResources",
    "UKHomeValueCellKeys",
    "UKHomeValueCells",
    "UKHomeValuesRead",
    "area_home_values_declared",
    "area_home_values_operation_parameters",
    "cell_rank_groups",
    "clone_zero_rows",
    "home_value_band_available",
    "home_value_cell_keys",
    "home_value_keys",
    "load_area_home_values_resources",
    "load_committed_area_home_values_resources",
    "load_home_value_cells",
    "localise_area_home_values",
    "quotients_the_uprating_returns",
    "read_home_values",
    "reread_area_home_values",
    "support_clip_exemptions",
]

#: The operation the WAS stage declares to localise its home values.
AREA_HOME_VALUES_OPERATION_KIND = "localise_main_residence_value"
#: The keyed stream the rank's tie-breaks draw on: seed source NONE and a
#: fixed stream, as ruled for ``regional_home_values`` on 9 Nov (C-43). It is
#: this step's own; the stage's operation declares it, so its contract hash
#: covers it. Method v3 keeps it, so an owner that falls back to its
#: constituency reads the point method v2 gave it.
AREA_HOME_VALUES_STREAM = (
    "sha256-u53-v1",
    "uk-spine-area-home-values-v1",
    0,
    0,
)
METHOD_VERSION = "uk-spine-area-home-values-v3"
#: The three artifacts the WAS stage declares for this step (role, resource):
#: the stock table's value block the owners' cells are read off, the
#: constituency knots the fallback reads, and the regional reference the
#: factor reads.
CELLS_ARTIFACT_ROLE = "cell_value_knots"
CELLS_RESOURCE = STOCK_CELL_RESOURCES["value"]
KNOTS_ARTIFACT_ROLE = "value_knots"
KNOTS_RESOURCE = "high_value_home_value_knots.json"
REGIONAL_REFERENCE_ARTIFACT_ROLE = "regional_reference"
_ARTIFACTS = (
    (CELLS_ARTIFACT_ROLE, CELLS_RESOURCE),
    (KNOTS_ARTIFACT_ROLE, KNOTS_RESOURCE),
    (REGIONAL_REFERENCE_ARTIFACT_ROLE, UK_REGIONAL_LAND_VALUES_RESOURCE),
)
#: The level of the cells the values are read at: an MSOA × a council tax
#: band, the stock table's grain (microcosm#1524).
CELLS_LEVEL = "msoa_council_tax_band"
#: The knots' level the fallback reads at.
KNOTS_LEVEL = "constituency"
#: The rank basis of the owners that read their cell: their region, IMD
#: decile and band, the area draw's cell (:func:`cell_rank_groups`), and
#: their clone, beside the constituency rank of the owners that fall back
#: (``property_localisation.OWNER_RANK_BASIS``).
CELL_RANK_BASIS = "weighted_slice_within_region_imd_decile_band_and_clone"
#: The household columns of the key: the assigned MSOA, the band and whether
#: the survey gave the band; and the root's IMD decile, which with the region
#: and the band sets the group a cell reader ranks in.
MSOA_COLUMN = AREA_TYPE_TO_CROSSWALK_COLUMN["msoa"]
BAND_COLUMN = "council_tax_band"
BAND_OBSERVED_COLUMN = FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN
DECILE_COLUMN = FRS_IMD_DECILE_COLUMN
#: The sources an owner's home is read off, as the evidence counts them: its
#: cell, or its constituency for one of three reasons. The codes the reader
#: returns index this tuple from 1; 0 is a row the step does not read.
HOME_VALUE_SOURCES = (
    "msoa_band_cell",
    "constituency_band_not_observed",
    "constituency_cell_missing",
    "constituency_cell_without_owner_homes",
)
_NOT_READ = 0
_CELL = 1
_BAND_NOT_OBSERVED = 2
_CELL_MISSING = 3
_NO_OWNER_HOMES = 4
#: The knots' region codes for the FRS regions they cover. Wales is the
#: country code the knots use, not the placeholder region code the area
#: assignment keeps for it (``W99999999``). The evidence counts by these
#: codes, which the home-value ranking gate declares.
FRS_REGION_TO_KNOTS_REGION: Mapping[str, str] = MappingProxyType(
    {
        **{
            region: code
            for region, code in FRS_REGION_TO_REGION_CODE.items()
            if code.startswith("E12")
        },
        "WALES": "W92000004",
    }
)
#: The WAS columns the support clip leaves to this step: a localised home can
#: pass the donor's largest main residence, and the property total with it
#: (C-18). The WAS stage's support clip declares them exempt.
AREA_HOME_VALUES_EXEMPT_COLUMNS = ("main_residence_value", "property_wealth")
_CONSTITUENCY_COLUMN = AREA_TYPE_TO_CROSSWALK_COLUMN["constituency"]
# The SPI branch also identifies the copies that use their drawn band in
# atomic_area_conditioning.uk_draw_inputs. G8 only needs the branch marker.
_SUPPORT_BRANCH = next(
    branch
    for branch in UK_COPY_LINEAGE.branches
    if branch.name == "spi_support_channel"
)
_CHANNEL_COLUMN = _SUPPORT_BRANCH.marker
#: The household column whose SPI marker :func:`home_value_band_available`
#: reads, for a caller that applies the band rule to its own columns.
SUPPORT_CHANNEL_COLUMN = _CHANNEL_COLUMN
#: The household columns the step reads, besides ``source_household_id``,
#: the true source its evidence counts by, the support channel the factor's
#: mean leaves SPI rows out of, and the clone index the evidence counts clone
#: 0 by, where the frame carries one.
AREA_HOME_VALUES_INPUTS = (
    "household_id",
    "region",
    "tenure_type",
    _CONSTITUENCY_COLUMN,
    MSOA_COLUMN,
    BAND_COLUMN,
    BAND_OBSERVED_COLUMN,
    DECILE_COLUMN,
)
_CLONE_INDEX_COLUMN = ladder_clone_index_column("household")
#: The top decile code the root writes; it writes the unobserved code
#: (``FRS_IMD_DECILE_UNOBSERVED``) where none is observed.
_IMD_DECILE_TOP = 10
_WHAT = "The area home values"


def area_home_values_operation_parameters() -> dict[str, object]:
    """The reviewed operation the WAS stage must declare verbatim.

    The draw it reads and where, the rows it rewrites, the rank and its
    stream, the cells and their key, the fallback knots and their level, the
    value and the factor it is divided by, the region map its evidence counts
    by, the rank basis it keeps and the rows it leaves.
    """

    return {
        "value_column": "main_residence_value",
        "after_segment": 2,
        "rows": (
            "owner households (tenure owned outright or with a mortgage) with a "
            "positive drawn main_residence_value in the FRS regions of England "
            "and Wales"
        ),
        "rank": (
            "a point inside the row's weighted slice of the drawn "
            "main_residence_value among the owner households of its key and "
            "geographic clone with a positive draw, both support channels, at "
            "the stage's household weights, ordered by the draw, ties broken by "
            "a draw keyed on the household id, each row's slice as wide as its "
            "weight and its point drawn keyed on the household id; the key is "
            "the row's (msoa_code, council_tax_band) cell where it reads one, "
            "ranked among the owners that read a cell in its region, imd_decile "
            "and council_tax_band, the cell the area draw draws its area in, "
            "the decile missing on SPI rows and where the survey observes "
            "none, as the draw has it; and otherwise its assigned constituency, "
            "ranked among every England and Wales owner there"
        ),
        "stream": list(AREA_HOME_VALUES_STREAM),
        "cells": CELLS_RESOURCE,
        "cells_level": CELLS_LEVEL,
        "msoa_column": MSOA_COLUMN,
        "band_column": BAND_COLUMN,
        "band_observed_column": BAND_OBSERVED_COLUMN,
        "decile_column": DECILE_COLUMN,
        "knots": KNOTS_RESOURCE,
        "knots_level": KNOTS_LEVEL,
        "constituency_column": _CONSTITUENCY_COLUMN,
        "fallback": (
            "use the housing shell's drawn band on SPI rows and the observed "
            "band on FRS rows. An owner without such a band, whose "
            "(msoa_code, council_tax_band) cell the value block lacks, or whose "
            "cell holds no owner-occupied home (private_count times "
            "owner_share_of_private is zero) reads its assigned constituency's "
            "knots, as method uk-spine-area-home-values-v2 read every owner; "
            "the evidence counts the sources by what they read"
        ),
        "regional_reference": UK_REGIONAL_LAND_VALUES_RESOURCE,
        "value": (
            "np.interp(rank, grid, the key's knots: its cell's from the value "
            "block, else its constituency's) divided by the FRS region's "
            "factor, a home at its knots' cap taking the largest quotient the "
            "factor multiplies back to the cap or below"
        ),
        "factor": (
            "avg_house_price / unweighted_mean(drawn main_residence_value | "
            "region, geographic clone 0's FRS-base owners, >0), the regional "
            "property uprating's factor on the draw"
        ),
        "region_map": dict(sorted(FRS_REGION_TO_KNOTS_REGION.items())),
        "rank_basis_column": RANK_BASIS_COLUMN,
        "slice_point_column": SLICE_POINT_COLUMN,
        "kept": (
            "Scotland, Northern Ireland, renters and owners without a positive "
            "draw keep the draw"
        ),
        "method": METHOD_VERSION,
    }


def support_clip_exemptions(stage: SourceStageSpec) -> frozenset[str]:
    """The columns the WAS stage's ``support_clip`` declares exempt.

    The declared ``exempt`` list, as ``etb_services.support_clip_exempt``
    reads its stage's: none, unless the stage declares the area home values,
    whose two columns :func:`area_home_values_declared` holds it to.
    """

    exempt: set[str] = set()
    for operation in stage.operations:
        if operation.kind == "support_clip":
            declared = operation.parameters.get("exempt")
            if declared:
                exempt |= {str(column) for column in declared}
    return frozenset(exempt)


def area_home_values_declared(stage: SourceStageSpec) -> bool:
    """Whether the WAS stage declares this step, held to its reviewed form.

    Declared, the stage carries :data:`AREA_HOME_VALUES_OPERATION_KIND` once,
    with :func:`area_home_values_operation_parameters` verbatim; the value
    block, the knots and the regional reference as artifacts, each with
    ``runtime_sha256_required``; ``main_residence_value_rank_basis`` and
    ``main_residence_value_slice_point`` among its outputs; and its support
    clip exempting exactly :data:`AREA_HOME_VALUES_EXEMPT_COLUMNS`. Undeclared,
    it carries neither output nor a support clip exemption. Anything between
    is refused, since a half declaration would clip a localised home back to
    the donor's range, drop the rank basis the regional uprating divides by,
    or drop the point a moved high-value support copy reads its home at.
    """

    operations = [
        operation
        for operation in stage.operations
        if operation.kind == AREA_HOME_VALUES_OPERATION_KIND
    ]
    exempt = support_clip_exemptions(stage)
    kept = (RANK_BASIS_COLUMN, SLICE_POINT_COLUMN)
    if not operations:
        if any(column in stage.outputs for column in kept) or exempt:
            raise ValueError(
                f"The WAS stage declares one of {list(kept)} or a support clip "
                f"exemption without {AREA_HOME_VALUES_OPERATION_KIND!r}; they "
                "belong to the area home values (microcosm#931)."
            )
        return False
    if len(operations) != 1:
        raise ValueError(
            f"The WAS stage declares {AREA_HOME_VALUES_OPERATION_KIND!r} more "
            "than once."
        )
    if dict(operations[0].parameters) != area_home_values_operation_parameters():
        raise ValueError(
            f"The WAS stage's {AREA_HOME_VALUES_OPERATION_KIND!r} differs from the "
            "reviewed operation area_home_values states (microcosm#931)."
        )
    declared = sorted(
        (str(artifact.get("role")), str(artifact.get("resource")))
        for artifact in stage.artifacts
        if artifact.get("runtime_sha256_required") is True
        and (str(artifact.get("role")), str(artifact.get("resource"))) in _ARTIFACTS
    )
    if declared != sorted(_ARTIFACTS):
        raise ValueError(
            f"The area home values read the artifacts {list(_ARTIFACTS)} (role, "
            "resource), each once with runtime_sha256_required: true."
        )
    if RANK_BASIS_COLUMN not in stage.outputs:
        raise ValueError(
            f"The area home values keep the draw as {RANK_BASIS_COLUMN!r}, which "
            "the WAS stage must declare among its outputs."
        )
    if SLICE_POINT_COLUMN not in stage.outputs:
        raise ValueError(
            f"The area home values keep each owner's point as "
            f"{SLICE_POINT_COLUMN!r}, which the WAS stage must declare among its "
            "outputs (microcosm#1815)."
        )
    if exempt != set(AREA_HOME_VALUES_EXEMPT_COLUMNS):
        raise ValueError(
            "The area home values need the WAS support clip to exempt exactly "
            f"{list(AREA_HOME_VALUES_EXEMPT_COLUMNS)}, which a localised home "
            "can lift past the donor's range (C-18)."
        )
    return True


@dataclass(frozen=True)
class UKHomeValueCells:
    """The stock table's value block, indexed by its (MSOA, band) key.

    ``keys`` holds each row's ``"<msoa>|<band>"`` in the block's row order,
    ``owner_homes`` each row's owner-occupied homes (private count × owner
    share), which a cell must hold to be read, ``basis_year`` the block's
    price basis and ``sha256`` its bytes' digest.
    """

    values: StockCellValues = field(repr=False)
    keys: pd.Index = field(repr=False)
    owner_homes: np.ndarray = field(repr=False)
    basis_year: int
    sha256: str


@dataclass(frozen=True)
class UKHomeValueCellKeys:
    """A value block's cells as :func:`home_value_keys` reads them.

    ``keys`` holds each row's ``"<msoa>|<band>"`` in the block's row order and
    ``owner_homes`` each row's owner-occupied homes (private count × owner
    share), which a cell must hold to be read.
    """

    keys: pd.Index = field(repr=False)
    owner_homes: np.ndarray = field(repr=False)


def home_value_cell_keys(values: StockCellValues) -> UKHomeValueCellKeys:
    """The keys and owner-occupied homes of the parsed value block ``values``.

    This is the index :func:`load_home_value_cells` builds, for a caller that
    holds the parsed block, such as the household land overlay
    (microcosm#1521).
    """

    keys = pd.Index(
        np.char.add(
            np.char.add(values.msoa.astype(str), "|"), values.band.astype(str)
        ).astype(object)
    )
    return UKHomeValueCellKeys(
        keys=keys, owner_homes=values.private_count * values.owner_share
    )


#: Value blocks already parsed, by their bytes' SHA-256: the copy hold and
#: the stage read the same 14 MB block, which takes a second to parse.
_CELLS_BY_SHA256: dict[str, UKHomeValueCells] = {}
_CELLS_KEPT = 4


def load_home_value_cells(payload: bytes) -> UKHomeValueCells:
    """The value block from its bytes, through the stock table's own loader,
    with its key index; a block already parsed in this process is reused by
    its digest."""

    digest = hashlib.sha256(payload).hexdigest()
    cached = _CELLS_BY_SHA256.get(digest)
    if cached is not None:
        return cached
    values = load_uk_stock_cells_value(payload)
    basis_year = json.loads(payload.decode("utf-8")).get("basis_year")
    if isinstance(basis_year, bool) or not isinstance(basis_year, int):
        raise ValueError(f"{CELLS_RESOURCE} declares no integer basis_year.")
    index = home_value_cell_keys(values)
    cells = UKHomeValueCells(
        values=values,
        keys=index.keys,
        owner_homes=index.owner_homes,
        basis_year=int(basis_year),
        sha256=digest,
    )
    if len(_CELLS_BY_SHA256) >= _CELLS_KEPT:
        _CELLS_BY_SHA256.pop(next(iter(_CELLS_BY_SHA256)))
    _CELLS_BY_SHA256[digest] = cells
    return cells


@dataclass(frozen=True)
class UKAreaHomeValuesResources:
    """The value block, the constituency knots and the regional reference,
    parsed, with their bytes' SHA-256."""

    knots: ValueKnots = field(repr=False)
    regional_reference: Mapping[str, Any] = field(repr=False)
    cells: UKHomeValueCells = field(repr=False)
    knots_sha256: str
    regional_reference_sha256: str
    cells_sha256: str


def load_area_home_values_resources(
    *, cells: bytes, knots: bytes, regional_reference: bytes
) -> UKAreaHomeValuesResources:
    """The three resources from their bytes: the value block through the stock
    table's loader, the knots through the property loader, the regional
    reference as the regional uprating reads it.

    Refused, by name: a value block and knots on different price bases, since
    an owner's value then depends on which of the two it reads.
    """

    loaded_cells = load_home_value_cells(cells)
    loaded_knots = load_value_knots(knots)
    if loaded_cells.basis_year != loaded_knots.basis_year:
        raise ValueError(
            f"{_WHAT} read {CELLS_RESOURCE} and {KNOTS_RESOURCE} on one price "
            "basis; their basis_year values differ."
        )
    return UKAreaHomeValuesResources(
        knots=loaded_knots,
        regional_reference=json.loads(regional_reference.decode("utf-8")),
        cells=loaded_cells,
        knots_sha256=hashlib.sha256(knots).hexdigest(),
        regional_reference_sha256=hashlib.sha256(regional_reference).hexdigest(),
        cells_sha256=loaded_cells.sha256,
    )


@functools.cache
def load_committed_area_home_values_resources() -> UKAreaHomeValuesResources:
    """The committed value block, knots and regional reference the stage
    declares, read once per process."""

    package = files("microcosm.build.uk")
    return load_area_home_values_resources(
        cells=package.joinpath(CELLS_RESOURCE).read_bytes(),
        knots=package.joinpath(KNOTS_RESOURCE).read_bytes(),
        regional_reference=package.joinpath(
            UK_REGIONAL_LAND_VALUES_RESOURCE
        ).read_bytes(),
    )


def _as_strings(values: object) -> np.ndarray:
    array = np.asarray(values)
    return array if array.dtype.kind == "U" else array.astype(str)


def _drawn_band_rows(household: pd.DataFrame) -> np.ndarray:
    """Whether each row is an SPI copy, whose band the housing shell drew: the
    rows the area draw reads a drawn band and no decile on
    (``atomic_area_conditioning.uk_draw_inputs``). A table without the
    support channel's marker has none."""

    if _CHANNEL_COLUMN not in household:
        return np.zeros(len(household), dtype=bool)
    drawn = household[_CHANNEL_COLUMN].eq(_SUPPORT_BRANCH.copy)
    return drawn.to_numpy(dtype=bool, na_value=False)


def home_value_band_available(household: pd.DataFrame) -> np.ndarray:
    """Use the same bands as the area draw (atomic_area_conditioning.uk_draw_inputs).

    SPI rows inherit a flag about their FRS parent's band. The housing shell
    draws their own band before area assignment, irrespective of that flag.
    """

    flag = household[BAND_OBSERVED_COLUMN]
    if not pd.api.types.is_bool_dtype(flag.dtype) or flag.isna().any():
        raise ValueError(
            f"{_WHAT} read {BAND_OBSERVED_COLUMN!r} as a complete boolean column, "
            "as the root writes it (microcosm#931)."
        )
    return flag.to_numpy(dtype=bool) | _drawn_band_rows(household)


def _imd_deciles(household: pd.DataFrame) -> np.ndarray:
    """The root's IMD decile on every row, refused by name unless it is the
    complete integer column of codes the root writes (microcosm#931)."""

    decile = household[DECILE_COLUMN]
    if (
        not pd.api.types.is_integer_dtype(decile.dtype)
        or pd.api.types.is_bool_dtype(decile.dtype)
        or decile.isna().any()
    ):
        raise ValueError(
            f"{_WHAT} read {DECILE_COLUMN!r} as a complete integer column, as "
            "the root writes it (microcosm#931)."
        )
    values = decile.to_numpy(dtype=np.int64)
    if np.any((values < FRS_IMD_DECILE_UNOBSERVED) | (values > _IMD_DECILE_TOP)):
        raise ValueError(
            f"{_WHAT} read {DECILE_COLUMN!r} as a decile or the root's code for "
            "none observed (microcosm#931)."
        )
    return values


def cell_rank_groups(household: pd.DataFrame, reads_cell: np.ndarray) -> np.ndarray:
    """Each row's rank group: a label on the rows that read their cell, ``""``
    on every other row.

    A row that reads its (MSOA, band) cell ranks among the rows that read a
    cell in its region, IMD decile and council tax band: the cell the area
    draw draws its area in (``atomic_area_conditioning.uk_draw_inputs``), so
    its point does not depend on the MSOA it drew (María's review of
    microcosm#2117). As in the draw, the decile is missing on an SPI copy
    and where the survey observes none, so those rows rank in their region
    and band. The caller ranks each group within each geographic clone. The
    label opens with the knots' region code, an England or Wales code, which
    :func:`owner_slice_uniforms` ranks; a label names no household.

    Refused, by name: an IMD decile column that is not the root's, and a row
    that reads its cell outside the knots' regions.
    """

    reads = np.asarray(reads_cell, dtype=bool)
    if reads.shape != (len(household),):
        raise ValueError(f"{_WHAT} rank one flag per household row.")
    decile = _imd_deciles(household)
    region = household["region"].astype(str).to_numpy()
    code = np.asarray(
        [FRS_REGION_TO_KNOTS_REGION.get(name, "") for name in region], dtype=str
    )
    if np.any(reads & (code == "")):
        raise ValueError(
            f"{_WHAT} rank a cell reader within its FRS region, which must be "
            "one of the knots' regions (microcosm#1521)."
        )
    no_decile = _drawn_band_rows(household) | (decile == FRS_IMD_DECILE_UNOBSERVED)
    decile_text = np.where(no_decile, "", decile.astype(str))
    band = _as_strings(household[BAND_COLUMN])
    label = np.char.add(
        np.char.add(np.char.add(np.char.add(code, "|"), decile_text), "|"), band
    )
    return np.where(reads, label, "").astype(object)


def home_value_keys(
    *,
    msoa_code: np.ndarray,
    council_tax_band: np.ndarray,
    band_available: np.ndarray,
    cells: UKHomeValueCells | UKHomeValueCellKeys,
) -> tuple[np.ndarray, np.ndarray]:
    """Each row's cell of the value block and the source it would read.

    Returns the row of the block each household's key names (``-1`` where it
    reads no cell) and its source code (:data:`HOME_VALUE_SOURCES` from 1):
    its cell where its band is available and its (MSOA, band) cell holds
    owner-occupied homes, else the constituency for the first reason that
    holds: no usable band, the cell missing, the cell without owner
    homes. Whether the row is an owner the step reads is the caller's.
    """

    msoa = _as_strings(msoa_code)
    band = _as_strings(council_tax_band)
    available = np.asarray(band_available, dtype=bool)
    if not (len(msoa) == len(band) == len(available)):
        raise ValueError(f"{_WHAT} read one MSOA, band and flag per household row.")
    keys = np.char.add(np.char.add(msoa, "|"), band).astype(object)
    row = np.asarray(cells.keys.get_indexer(keys), dtype=np.int64)
    owner_homes = np.zeros(len(row), dtype=float)
    present = row >= 0
    owner_homes[present] = cells.owner_homes[row[present]]
    source = np.full(len(row), _CELL, dtype=np.int64)
    source[~present] = _CELL_MISSING
    source[present & ~(owner_homes > 0)] = _NO_OWNER_HOMES
    source[~available] = _BAND_NOT_OBSERVED
    row[source != _CELL] = -1
    return row, source


@dataclass(frozen=True)
class UKHomeValuesRead:
    """Homes read at given points: every row's value read (its input value
    where it is not read), the rows read, each row's source code (0 where it
    is not read) and the cap of the knots each row read."""

    value: np.ndarray = field(repr=False)
    rows: np.ndarray = field(repr=False)
    source: np.ndarray = field(repr=False)
    cap: np.ndarray = field(repr=False)


def _cells_at_points(
    point: np.ndarray, cell_row: np.ndarray, cells: StockCellValues
) -> np.ndarray:
    """``np.interp(point, grid, knots of the row's cell)`` on every row, the
    cells sharing the block's one grid."""

    grid = cells.knot_grid
    upper = len(grid) - 2
    j = np.clip(np.searchsorted(grid, point, side="right") - 1, 0, upper)
    low = cells.knots[cell_row, j]
    high = cells.knots[cell_row, j + 1]
    slope = (high - low) / (grid[j + 1] - grid[j])
    return slope * (point - grid[j]) + low


def read_home_values(
    point: np.ndarray,
    *,
    constituency_code: np.ndarray,
    msoa_code: np.ndarray,
    council_tax_band: np.ndarray,
    band_available: np.ndarray,
    tenure_type: np.ndarray,
    value: np.ndarray,
    knots: ValueKnots,
    cells: UKHomeValueCells,
) -> UKHomeValuesRead:
    """Each owner row's home read at its ``point``: off its cell, else off its
    constituency (:func:`home_value_keys`).

    The rows read are the owners with a positive ``value`` whose constituency
    is in England or Wales, as the constituency read
    (:func:`~microcosm.build.uk_runtime.property_localisation.localise_main_residence_values`)
    reads them. A row that reads its cell takes ``np.interp`` at its point on
    the block's grid and its cell's knots, capped at the block's cap; a row
    that falls back takes that read on its constituency's knots. Every other
    row keeps its ``value`` bit for bit. The area home values, a moved
    high-value support copy's read again and the copies' hold read homes here,
    so all three read one rule.

    Refused, by name: a point of a row read outside the unit interval, a
    constituency without knots, and a value read that is not finite and
    non-negative.
    """

    point = np.asarray(point, dtype=float)
    value = np.asarray(value, dtype=float)
    codes = _as_strings(constituency_code)
    rows = owner_mask(tenure_type) & (value > 0) & _england_wales(codes)
    if not np.isfinite(point[rows]).all() or np.any(
        (point[rows] < 0) | (point[rows] >= 1)
    ):
        raise ValueError(f"{_WHAT} read each owner at a point of [0, 1).")
    cell_row, source = home_value_keys(
        msoa_code=msoa_code,
        council_tax_band=council_tax_band,
        band_available=band_available,
        cells=cells,
    )
    source = np.where(rows, source, _NOT_READ)
    reads_cell = source == _CELL
    falls_back = rows & ~reads_cell
    read, _ = localise_main_residence_values(
        u=point,
        constituency_code=np.where(falls_back, codes, ""),
        tenure_type=tenure_type,
        value=value,
        knots=knots,
    )
    if reads_cell.any():
        read[reads_cell] = _cells_at_points(
            point[reads_cell], cell_row[reads_cell], cells.values
        )
    if not np.isfinite(read).all() or np.any(read[rows] < 0):
        raise ValueError(f"{_WHAT} read must be finite and non-negative.")
    cap = np.where(reads_cell, cells.values.knot_cap, knots.cap)
    return UKHomeValuesRead(value=read, rows=rows, source=source, cap=cap)


@dataclass(frozen=True)
class UKAreaHomeValues:
    """The step on one household table: every row's value, rank basis and
    slice point, the rows rewritten, each row's source code, and what the
    evidence counts among clone-0 rows: the sources by region, by what they
    read and at the cap, and the cell rank's groups, the sources it ranks and
    those alone in their group or sharing it. The slice point is the uniform
    a rewritten row read its knots at; on every other row it is a keyed
    uniform that nothing reads. The counts are exact and print only rounded
    or banded; nothing here prints in the repr but the clone count, the
    knots' basis year and the digests."""

    value: np.ndarray = field(repr=False)
    rank_basis: np.ndarray = field(repr=False)
    slice_point: np.ndarray = field(repr=False)
    rewritten: np.ndarray = field(repr=False)
    source: np.ndarray = field(repr=False)
    clone_count: int
    sources_rewritten_by_region: Mapping[str, int] = field(repr=False)
    sources_by_home_value_source: Mapping[str, int] = field(repr=False)
    sources_at_cap: int = field(repr=False)
    ranking: str = field(repr=False)
    fallback_ranking: str = field(repr=False)
    rank_groups: int = field(repr=False)
    ranked_sources: int = field(repr=False)
    sources_alone_in_group: int = field(repr=False)
    sources_sharing_group: int = field(repr=False)
    knots_basis_year: int
    knots_sha256: str
    regional_reference_sha256: str
    cells_sha256: str

    def evidence(self) -> dict[str, object]:
        """The step's evidence block (C-16): rounded and banded counts of
        clone-0 sources, digests and declared constants; no value, sum or
        factor.

        ``cell_rank`` is the cell rank's receipt (Vahid's review of
        microcosm#2117): the groups clone 0's cell readers of positive weight
        rank in, the sources it ranks, and those with a row alone in its
        group, whose point is its keyed slice uniform whatever its draw. The
        groups print rounded as a count does. The share alone prints floored
        only where neither the sources alone nor the sources sharing a group
        print in a band, so it narrows no banded count; elsewhere it prints
        the band of the sources alone (``household_lineage``'s rule).
        """

        alone = rounded_count(self.sources_alone_in_group)
        sharing = rounded_count(self.sources_sharing_group)
        share_given = (
            self.sources_alone_in_group > 0
            and not isinstance(alone, str)
            and not isinstance(sharing, str)
        )
        return {
            "clone_count": int(self.clone_count),
            "counted_among": UK_COUNTED_AMONG_CLONE_ZERO,
            "sources_rewritten_by_region": {
                region: rounded_count(count)
                for region, count in sorted(self.sources_rewritten_by_region.items())
            },
            "sources_by_home_value_source": {
                name: rounded_count(self.sources_by_home_value_source.get(name, 0))
                for name in HOME_VALUE_SOURCES
            },
            "sources_at_cap": support_band(self.sources_at_cap),
            "knots_basis_year": int(self.knots_basis_year),
            "cells_level": CELLS_LEVEL,
            "cells_sha256": self.cells_sha256,
            "knots_sha256": self.knots_sha256,
            "knots_level": KNOTS_LEVEL,
            "regional_reference_sha256": self.regional_reference_sha256,
            "ranking": {
                "rank_basis": self.ranking,
                "fallback_rank_basis": self.fallback_ranking,
            },
            "cell_rank": {
                "groups": rounded_count(self.rank_groups),
                "ranked_sources": rounded_count(self.ranked_sources),
                "sources_alone_in_group": alone,
                "share_alone_in_group": (
                    floored_share(self.sources_alone_in_group / self.ranked_sources)
                    if share_given
                    else alone
                ),
            },
            "rank_basis_column": RANK_BASIS_COLUMN,
            "slice_point_column": SLICE_POINT_COLUMN,
            "stream": list(AREA_HOME_VALUES_STREAM),
            "method": METHOD_VERSION,
        }


def _require_columns(household: pd.DataFrame) -> None:
    missing = [
        column
        for column in (*AREA_HOME_VALUES_INPUTS, "source_household_id")
        if column not in household.columns
    ]
    if missing:
        raise ValueError(
            f"{_WHAT} read household {missing}, which the earlier spine stages "
            "write; the frame lacks them (microcosm#931)."
        )


def clone_zero_rows(household: pd.DataFrame) -> np.ndarray:
    """Whether each household row is geographic clone 0's: its
    ``household_clone_index`` is 0, or the table carries no index (one
    clone). A count taken among these rows does not grow with the clone count
    (C-44); the WAS stage's donor-range cap counts by it too."""

    if _CLONE_INDEX_COLUMN not in household.columns:
        return np.ones(len(household), dtype=bool)
    return household[_CLONE_INDEX_COLUMN].to_numpy(dtype=np.int64) == 0


def quotients_the_uprating_returns(
    knot_value: np.ndarray,
    rows: np.ndarray,
    region: np.ndarray,
    factors: Mapping[str, float],
    *,
    cap: float | np.ndarray,
) -> np.ndarray:
    """``knot_value`` with each of ``rows`` divided by its region's factor.

    The regional uprating multiplies the quotient back by the same factor,
    which returns it to the knot value to one rounding. A home read at its
    knots' ``cap`` (one cap, or each row's) takes the largest quotient whose
    product does not pass the cap, so the uprating never returns it one
    rounding above ``uk_support``'s price-paid bound (microcosm#931). A row
    whose region has no factor, and every row outside ``rows``, keeps its
    knot value bit for bit.
    """

    knot_value = np.asarray(knot_value, dtype=float)
    quotients = knot_value.copy()
    at_knots_cap = knot_value >= np.broadcast_to(
        np.asarray(cap, dtype=float), knot_value.shape
    )
    for name, factor in factors.items():
        members = rows & (region == name)
        quotient = knot_value[members] / factor
        capped = at_knots_cap[members]
        over = capped & (quotient * factor > knot_value[members])
        while over.any():
            quotient[over] = np.nextafter(quotient[over], 0.0)
            over = capped & (quotient * factor > knot_value[members])
        quotients[members] = quotient
    return quotients


def _require_area_nations(
    rows: np.ndarray,
    in_england_wales: np.ndarray,
    codes: np.ndarray,
    msoa: np.ndarray,
    *,
    what: str,
) -> None:
    """Refuse a row whose constituency or MSOA is not in its FRS region's
    nation: every such row in England and Wales needs both there, and no other
    row may hold either."""

    for column, area in ((_CONSTITUENCY_COLUMN, codes), (MSOA_COLUMN, msoa)):
        if not np.array_equal(rows & in_england_wales, rows & _england_wales(area)):
            raise ValueError(
                f"{what} read an owner's {column!r} in its FRS region's nation: "
                "every owner with a drawn home value in England and Wales needs "
                "one there, and no other owner may hold one; the area draw places "
                "each household in its own FRS region (microcosm#931)."
            )


def localise_area_home_values(
    household: pd.DataFrame,
    weights: np.ndarray,
    value: np.ndarray,
    *,
    resources: UKAreaHomeValuesResources,
) -> UKAreaHomeValues:
    """Every household row's main residence, England and Wales owners'
    localised (G8, form F, method v3).

    ``value`` is the WAS chain's segment-2 draw in ``household``'s row order,
    ``weights`` the stage's household weights in that order. Each England and
    Wales owner with a positive draw reads its key's knots at a keyed point
    inside its weighted slice of its rank group and geographic clone
    (:func:`owner_slice_uniforms`): where it reads its (MSOA, band) cell,
    among the owners that read a cell in its region, IMD decile and band, the
    cell the area draw draws its area in (:func:`cell_rank_groups`), so its
    point does not depend on the MSOA it drew; else its constituency, among
    every England and Wales owner there, so a fallback row takes method v2's
    value bit for bit (:func:`home_value_keys`, :func:`read_home_values`). The
    value is divided by its region's factor on geographic clone 0's draws; a
    home read at its knots' cap takes the largest quotient the factor
    multiplies back to the cap or below. Every other row keeps its draw bit
    for bit. A row's value depends on its own key, its rank group's or
    constituency's rows in its clone, its key's knots and its region's
    clone-0 factor, never on the table's row order; geographic clone 0's
    values are the one-clone frame's, to rounding.

    The evidence counts a source among clone 0's rows of positive weight: a
    row of zero weight carries no localised value into a weighted figure
    (``receipt_counts.distinct_count``, microcosm#1262). So does the cell
    rank's receipt: a row of zero weight holds a slice of no width, so a row
    of positive weight is alone in its group when no other row of positive
    weight ranks there.

    Refused, by name: a missing input column, a band flag that is not a
    boolean column or an IMD decile column that is not the root's; weights or
    draws that do not align or are not finite; an
    England and Wales owner with a positive draw whose ``constituency_code``
    or ``msoa_code`` is not in England and Wales, or another owner with a
    positive draw whose code is; a constituency without knots; a localised
    value that is not positive; and the refusals of the rank and the source
    reader.
    """

    _require_columns(household)
    drawn = np.asarray(value, dtype=float)
    weight = np.asarray(weights, dtype=float)
    if drawn.shape != (len(household),) or weight.shape != (len(household),):
        raise ValueError(
            f"{_WHAT} read one drawn value and one weight per household row."
        )
    if not np.isfinite(drawn).all():
        raise ValueError(f"{_WHAT} read finite drawn main residence values.")
    sources = source_household_ids(household, stage=_WHAT)
    region = household["region"].astype(str).to_numpy()
    tenure = household["tenure_type"].to_numpy()
    codes = _as_strings(household[_CONSTITUENCY_COLUMN])
    msoa = _as_strings(household[MSOA_COLUMN])
    band = _as_strings(household[BAND_COLUMN])
    available = home_value_band_available(household)
    in_england_wales = np.isin(region, list(FRS_REGION_TO_KNOTS_REGION))
    owners = owner_mask(tenure) & (drawn > 0)
    _require_area_nations(owners, in_england_wales, codes, msoa, what=_WHAT)
    stratum = (
        household[_CLONE_INDEX_COLUMN].to_numpy(dtype=np.int64)
        if _CLONE_INDEX_COLUMN in household.columns
        else np.zeros(len(household), dtype=np.int64)
    )
    key = household["household_id"].astype(str).to_numpy(dtype=object)
    _, key_source = home_value_keys(
        msoa_code=msoa,
        council_tax_band=band,
        band_available=available,
        cells=resources.cells,
    )
    reads_cell = owners & in_england_wales & (key_source == _CELL)
    group = cell_rank_groups(household, reads_cell)
    # Method v2's rank over every England and Wales owner of each
    # constituency, which the owners that fall back read at.
    seat_rank, seat_receipt = owner_slice_uniforms(
        key=key,
        cell=codes,
        stratum=stratum,
        tenure_type=tenure,
        value=drawn,
        weight=weight,
        stream=AREA_HOME_VALUES_STREAM,
    )
    # The rank over the owners that read a cell in each region, IMD decile and
    # band, the area draw's cell; every other row's group is blank, which
    # ranks nothing.
    cell_rank, _ = owner_slice_uniforms(
        key=key,
        cell=group,
        stratum=stratum,
        tenure_type=tenure,
        value=drawn,
        weight=weight,
        stream=AREA_HOME_VALUES_STREAM,
    )
    point = np.where(reads_cell, cell_rank, seat_rank)
    read = read_home_values(
        point,
        constituency_code=codes,
        msoa_code=msoa,
        council_tax_band=band,
        band_available=available,
        tenure_type=tenure,
        value=drawn,
        knots=resources.knots,
        cells=resources.cells,
    )
    knot_value, rewritten = read.value, read.rows
    if not np.array_equal(reads_cell, read.source == _CELL):
        raise AssertionError(f"{_WHAT} ranked and read different owners' cells.")
    if np.any(knot_value[rewritten] <= 0):
        raise ValueError(
            f"{_WHAT} read a knot value that is not positive: the regional "
            "uprating's owners are the rows with a positive main residence, so "
            "every owner the step ranks must keep one (microcosm#931)."
        )
    factor_table = household.loc[
        :,
        [
            column
            for column in ("region", _CHANNEL_COLUMN, _CLONE_INDEX_COLUMN)
            if column in household
        ],
    ].copy()
    factor_table["main_residence_value"] = drawn
    factors = regional_reference_factors(factor_table, resources.regional_reference)
    localised = quotients_the_uprating_returns(
        knot_value, rewritten, region, factors, cap=read.cap
    )
    if not np.isfinite(localised).all() or np.any(localised[rewritten] <= 0):
        raise ValueError(f"{_WHAT} must be finite and positive where they localise.")
    counted = clone_zero_rows(household)
    knots_region = np.asarray(
        [FRS_REGION_TO_KNOTS_REGION.get(name, "") for name in region], dtype=object
    )
    rewritten_by_region = {
        str(code): distinct_count(
            sources, rewritten & counted & (knots_region == code), weight
        )
        for code in sorted(set(knots_region[rewritten & counted]))
    }
    by_source = {
        name: distinct_count(
            sources, rewritten & counted & (read.source == code), weight
        )
        for code, name in enumerate(HOME_VALUE_SOURCES, start=1)
    }
    at_cap = distinct_count(
        sources, rewritten & counted & (knot_value >= read.cap), weight
    )
    # The cell rank's receipt: clone 0's cell readers of positive weight, the
    # groups they rank in, and the rows alone in theirs.
    ranked = reads_cell & counted & (weight > 0)
    labels, members = np.unique(group[ranked].astype(str), return_counts=True)
    alone = ranked & np.isin(group.astype(str), labels[members == 1])
    return UKAreaHomeValues(
        value=localised,
        rank_basis=drawn.copy(),
        slice_point=np.asarray(point, dtype=float),
        rewritten=rewritten,
        source=read.source,
        clone_count=geographic_clone_count(household, stage=_WHAT),
        sources_rewritten_by_region=MappingProxyType(rewritten_by_region),
        sources_by_home_value_source=MappingProxyType(by_source),
        sources_at_cap=int(at_cap),
        ranking=CELL_RANK_BASIS,
        fallback_ranking=str(seat_receipt["rank_basis"]),
        rank_groups=int(len(labels)),
        ranked_sources=int(distinct_count(sources, ranked, weight)),
        sources_alone_in_group=int(distinct_count(sources, alone, weight)),
        sources_sharing_group=int(distinct_count(sources, ranked & ~alone, weight)),
        knots_basis_year=int(resources.knots.basis_year),
        knots_sha256=resources.knots_sha256,
        regional_reference_sha256=resources.regional_reference_sha256,
        cells_sha256=resources.cells_sha256,
    )


#: The household columns the re-read reads, besides the copies' areas
#: before they were placed: the place, the key, the tenure, the home and its
#: total, and the point the WAS chain's area home values kept.
AREA_HOME_VALUES_REREAD_INPUTS = (
    "region",
    "tenure_type",
    _CONSTITUENCY_COLUMN,
    MSOA_COLUMN,
    BAND_COLUMN,
    BAND_OBSERVED_COLUMN,
    "main_residence_value",
    "property_wealth",
    SLICE_POINT_COLUMN,
)
#: The columns the re-read rewrites on a moved copy: its home and the property
#: total that holds it.
AREA_HOME_VALUES_REREAD_REWRITES = ("main_residence_value", "property_wealth")


@dataclass(frozen=True)
class UKAreaHomeValuesReread:
    """Homes read again at the keys copies were placed in: every row's main
    residence and property total, the rows read again, and the digests of the
    resources read. Nothing here prints in the repr but the digests."""

    value: np.ndarray = field(repr=False)
    property_wealth: np.ndarray = field(repr=False)
    reread: np.ndarray = field(repr=False)
    knots_sha256: str
    regional_reference_sha256: str
    cells_sha256: str


def _read_key(
    *,
    codes: np.ndarray,
    msoa: np.ndarray,
    band: np.ndarray,
    available: np.ndarray,
    cells: UKHomeValueCells,
) -> np.ndarray:
    """Each row's key as text: its cell's row of the value block where it
    reads one, else its constituency."""

    row, source = home_value_keys(
        msoa_code=msoa, council_tax_band=band, band_available=available, cells=cells
    )
    cell = np.char.add("cell:", row.astype(str))
    seat = np.char.add("constituency:", codes)
    return np.where(source == _CELL, cell, seat)


def reread_area_home_values(
    household: pd.DataFrame,
    *,
    rows: np.ndarray,
    constituencies_before: np.ndarray,
    msoas_before: np.ndarray,
    factors: Mapping[str, float],
    resources: UKAreaHomeValuesResources,
) -> UKAreaHomeValuesReread:
    """Read again the homes of the ``rows`` whose key changed.

    ``rows`` are households a stage placed again after the regional property
    uprating (the high-value support copies), ``constituencies_before`` and
    ``msoas_before`` every household's constituency and MSOA before that
    placement, and ``factors`` the uprating's factors
    (:func:`~microcosm.build.uk_runtime.regional_uprating.regional_reference_factors`
    on the kept draw, taken on the frame before the stage added rows). A copy
    keeps its parent's band and flag. Each of ``rows`` that is an England and
    Wales owner with a positive home and a key other than its former one (its
    cell where it reads one, else its constituency; :func:`home_value_keys`)
    reads its new key's knots at the point it kept
    (:data:`SLICE_POINT_COLUMN`, :func:`read_home_values`), divided by its
    region's factor as the area home values divide and multiplied back as the
    regional uprating multiplies: the value a household of that slice point
    holds there after both stages (microcosm#1815). Its property total moves
    by the same amount, so it stays the sum of its parts. Every other row
    keeps both columns bit for bit.

    Refused, by name: a missing input column; inputs that do not align; a
    placed row whose constituency or MSOA is in England and Wales and whose
    FRS region is not, or the reverse; a row read again whose point is not in
    the unit interval, below one; a constituency without knots; and a value
    read again that is not positive and finite.
    """

    missing = [
        column
        for column in AREA_HOME_VALUES_REREAD_INPUTS
        if column not in household.columns
    ]
    if missing:
        raise ValueError(
            f"{_WHAT} read again need household {missing}, which the WAS stage "
            "and the area stages write; the frame lacks them (microcosm#1815)."
        )
    rows = np.asarray(rows, dtype=bool)
    before = _as_strings(np.asarray(constituencies_before, dtype=object))
    msoa_before = _as_strings(np.asarray(msoas_before, dtype=object))
    if (
        rows.shape != (len(household),)
        or before.shape != (len(household),)
        or msoa_before.shape != (len(household),)
    ):
        raise ValueError(
            f"{_WHAT} read again take one flag, one former constituency and one "
            "former MSOA per household row."
        )
    region = household["region"].astype(str).to_numpy()
    codes = _as_strings(household[_CONSTITUENCY_COLUMN])
    msoa = _as_strings(household[MSOA_COLUMN])
    band = _as_strings(household[BAND_COLUMN])
    available = home_value_band_available(household)
    tenure = household["tenure_type"].to_numpy()
    value = household["main_residence_value"].to_numpy(dtype=float)
    total = household["property_wealth"].to_numpy(dtype=float)
    point = household[SLICE_POINT_COLUMN].to_numpy(dtype=float)
    in_england_wales = np.isin(region, list(FRS_REGION_TO_KNOTS_REGION))
    for column, area in ((_CONSTITUENCY_COLUMN, codes), (MSOA_COLUMN, msoa)):
        if not np.array_equal(rows & in_england_wales, rows & _england_wales(area)):
            raise ValueError(
                f"{_WHAT} read again need each placed household's {column!r} in "
                "its FRS region's nation: a copy is placed in its parent's "
                "region (microcosm#931)."
            )
    key_kwargs = {"band": band, "available": available, "cells": resources.cells}
    changed = _read_key(codes=codes, msoa=msoa, **key_kwargs) != _read_key(
        codes=before, msoa=msoa_before, **key_kwargs
    )
    reread = rows & in_england_wales & changed & owner_mask(tenure) & (value > 0)
    new_value = value.copy()
    new_total = total.copy()
    if reread.any():
        moved_point = point[reread]
        if (
            not np.isfinite(moved_point).all()
            or np.any(moved_point < 0)
            or np.any(moved_point >= 1)
        ):
            raise ValueError(
                f"{_WHAT} read again at {SLICE_POINT_COLUMN!r}, a point of the "
                "unit interval, below one, on every row the WAS stage localised "
                "(microcosm#1815)."
            )
        read = read_home_values(
            moved_point,
            constituency_code=codes[reread],
            msoa_code=msoa[reread],
            council_tax_band=band[reread],
            band_available=available[reread],
            tenure_type=tenure[reread],
            value=value[reread],
            knots=resources.knots,
            cells=resources.cells,
        )
        moved_region = region[reread]
        every = np.ones(len(read.value), dtype=bool)
        uprated = quotients_the_uprating_returns(
            read.value, every, moved_region, factors, cap=read.cap
        )
        for name, factor in factors.items():
            members = moved_region == name
            # The product the regional uprating takes on a localised home.
            uprated[members] = uprated[members] * factor
        if not np.isfinite(uprated).all() or np.any(uprated <= 0):
            raise ValueError(
                f"{_WHAT} read again must be finite and positive (microcosm#1815)."
            )
        new_value[reread] = uprated
        # The total keeps its other parts: what it held beside the former
        # home, never below zero by a rounding, and the home read again.
        new_total[reread] = np.maximum(total[reread] - value[reread], 0.0) + uprated
    return UKAreaHomeValuesReread(
        value=new_value,
        property_wealth=new_total,
        reread=reread,
        knots_sha256=resources.knots_sha256,
        regional_reference_sha256=resources.regional_reference_sha256,
        cells_sha256=resources.cells_sha256,
    )


@dataclass(frozen=True)
class UKAreaHomeValuesLocaliser:
    """The step bound to one WAS stage frame, for ``impute_was_wealth``.

    Built from the frame the WAS stage runs on, before its chain draws:
    the household columns the step reads and the stage's household weights.
    Called with the segment-2 draw, it returns
    :func:`localise_area_home_values`' result.
    """

    household: pd.DataFrame = field(repr=False)
    weights: np.ndarray = field(repr=False)
    resources: UKAreaHomeValuesResources = field(repr=False)

    @classmethod
    def from_frame(
        cls, frame: Frame, *, resources: UKAreaHomeValuesResources
    ) -> UKAreaHomeValuesLocaliser:
        if not isinstance(frame, Frame):
            raise TypeError(f"{_WHAT} read the households of a Frame.")
        household = frame.table("household")
        _require_columns(household)
        columns = [
            column
            for column in (
                *AREA_HOME_VALUES_INPUTS,
                "source_household_id",
                _CHANNEL_COLUMN,
                _CLONE_INDEX_COLUMN,
            )
            if column in household.columns
        ]
        return cls(
            household=household.loc[:, columns].copy(),
            weights=np.asarray(frame.weights_for("household").values, dtype=float),
            resources=resources,
        )

    def __call__(self, value: np.ndarray) -> UKAreaHomeValues:
        return localise_area_home_values(
            self.household, self.weights, value, resources=self.resources
        )
