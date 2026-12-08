"""Owner ranks, home-value knots and band mixes by area (microcosm#1240, microcosm#931).

The spine's WAS chain reads each England and Wales owner's main residence off
its assigned constituency's knots (``uk/high_value_home_value_knots.json``,
winsorised at the declared cap), at a keyed point inside the owner's weighted
slice of its constituency and geographic clone (``area_home_values``, G8).
This module holds what that step reads: the knots loader, the owner mask, the
slices with their keyed draws (:func:`owner_slice_uniforms`) and the read
itself (:func:`localise_main_residence_values`). ``high_value_home_support`` takes its
stratum from :data:`SUPPORT_STRATUM_LOWER`, and ``tools/uk_private_rent_pool.py``
keys households with :func:`spine_household_keys`.

These functions first served the dense line's two post-geography nodes,
``uk.full.property.value`` and ``uk.full.property.band`` (microcosm#1240), which
microcosm#931 retired, with the band mixes' loaders, the band draw and the
value interpolation they alone read.

Everything here is pure: callers hand these functions arrays and resources and
write the results back.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.atomic_household_identity import household_draw_key
from microcosm.build.uk_runtime.household_lineage import (
    uk_household_clone_paths,
    without_geographic_branch,
)
from microcosm.build.uk_runtime.tenure_constants import (
    UK_TENURE_OWNED_OUTRIGHT,
    UK_TENURE_OWNED_WITH_MORTGAGE,
    UK_TENURE_TYPE_TO_CATEGORY,
)
from microcosm.graph.randomness import keyed_uniform

__all__ = [
    "BAND_MIX_SOURCE",
    "OWNER_RANK_BASIS",
    "PROPERTY_STREAM_EXPERIMENT",
    "RANK_BASIS_COLUMN",
    "SCOTLAND_BAND_MIX_SOURCE",
    "SLICE_POINT_COLUMN",
    "SUPPORT_STRATUM_LOWER",
    "QUANTILES_SOURCE",
    "ValueKnots",
    "load_value_knots",
    "localise_main_residence_values",
    "owner_slice_uniforms",
    "spine_household_keys",
]

QUANTILES_SOURCE = "uk_price_paid_quantiles"
BAND_MIX_SOURCE = "uk_voa_band_mix"
#: The Scottish Government's chargeable dwellings by council-tax band per
#: council area (CTAXBASE), vendored from Chronicle (microcosm#1095 B12).
SCOTLAND_BAND_MIX_SOURCE = "uk_scotgov_band_mix"
PROPERTY_STREAM_EXPERIMENT = "uk-post-clone-property-localisation-v1"
#: Owner households at or above this within-region rank are the high-value
#: support stratum (microcosm#1240 fix 1, ruled top 5%).
SUPPORT_STRATUM_LOWER = 0.95
#: The WAS chain's segment-2 draw of the main residence, which its area home
#: values keep beside the value they read off the owner's constituency and
#: the regional property uprating divides by (``area_home_values``,
#: microcosm#931). The release boundary drops it.
RANK_BASIS_COLUMN = "main_residence_value_rank_basis"
#: The point each owner reads its constituency's knots at
#: (:func:`owner_slice_uniforms`), which the area home values keep beside the
#: draw, so that a high-value support copy placed in another constituency
#: reads its home there at its parent's point (microcosm#1815). It is read on
#: the rows the step localised alone, and the release boundary drops it.
SLICE_POINT_COLUMN = "main_residence_value_slice_point"
KNOTS_KIND = "uk_high_value_home_value_knots"
_OWNER_CATEGORIES = frozenset({UK_TENURE_OWNED_OUTRIGHT, UK_TENURE_OWNED_WITH_MORTGAGE})
#: The process names of the owners' keyed draws: the tie-break among equal
#: values and the point inside each row's slice. The spine keys each row on its
#: own id (``area_home_values``, microcosm#931).
_TIE_BREAK = "tie_break"
_SLICE = "slice"
_IDENTITY = "identity"
#: The rank basis :func:`owner_slice_uniforms` reports, which the home-value
#: ranking gate declares (microcosm#931).
OWNER_RANK_BASIS = "weighted_slice_within_constituency_and_clone"


# ----------------------------------------------------------------------------
# Resources


@dataclass(frozen=True)
class ValueKnots:
    """Per-constituency weighted quantiles of the basis value."""

    grid: np.ndarray
    quantiles: Mapping[str, np.ndarray]
    cap: float
    basis_year: int
    inputs_sha256: str
    method: str


def load_value_knots(payload: bytes) -> ValueKnots:
    data = json.loads(payload.decode("utf-8"))
    if data.get("kind") != KNOTS_KIND or data.get("schema_version") != 1:
        raise ValueError("The value knots resource is not a schema-1 knots resource.")
    grid = np.asarray(data["grid"], dtype=float)
    if grid.ndim != 1 or len(grid) < 2 or grid[0] != 0.0 or grid[-1] != 1.0:
        raise ValueError("The value knots grid must run from 0 to 1.")
    if np.any(np.diff(grid) <= 0):
        raise ValueError("The value knots grid must increase strictly.")
    cap = float(data["cap"])
    if not cap > 0:
        raise ValueError("The value knots cap must be positive.")
    levels = data.get("levels") or {}
    seats = levels.get("constituency") or {}
    if not seats:
        raise ValueError("The value knots resource carries no constituency knots.")
    quantiles: dict[str, np.ndarray] = {}
    for code, entry in seats.items():
        values = np.asarray(entry["quantiles"], dtype=float)
        if values.shape != grid.shape:
            raise ValueError(f"Constituency {code} knots do not match the grid.")
        if np.any(~np.isfinite(values)) or np.any(values < 0) or np.any(values > cap):
            raise ValueError(f"Constituency {code} knots are outside [0, cap].")
        if np.any(np.diff(values) < 0):
            raise ValueError(f"Constituency {code} knots are not non-decreasing.")
        quantiles[str(code)] = values
    return ValueKnots(
        grid=grid,
        quantiles=quantiles,
        cap=cap,
        basis_year=int(data["basis_year"]),
        inputs_sha256=str(data.get("inputs_sha256") or ""),
        method=str(data.get("method") or ""),
    )


# ----------------------------------------------------------------------------
# Keys and uniforms


def spine_household_keys(
    household: pd.DataFrame, *, source: str, source_vintage: str
) -> np.ndarray:
    """Each household's key over its clone path without the geographic
    branch, so a record's geographic clones share one.

    ``tools/uk_private_rent_pool.py`` matches the pool rows of dense runs
    built before microcosm#931 to their spine households with it.
    """
    source_ids, paths = uk_household_clone_paths(household)
    spine_paths = without_geographic_branch(paths)
    keys = [
        household_draw_key(
            source=source,
            source_vintage=source_vintage,
            source_household_id=source_id,
            clone_path=path,
        )
        for source_id, path in zip(source_ids, spine_paths, strict=True)
    ]
    return np.asarray(keys, dtype=object)


def owner_mask(tenure_type: np.ndarray) -> np.ndarray:
    categories = np.array(
        [
            UK_TENURE_TYPE_TO_CATEGORY.get(str(key), "")
            for key in np.asarray(tenure_type)
        ],
        dtype=object,
    )
    return np.isin(categories, list(_OWNER_CATEGORIES))


def owner_slice_uniforms(
    *,
    key: np.ndarray,
    cell: np.ndarray,
    stratum: np.ndarray,
    tenure_type: np.ndarray,
    value: np.ndarray,
    weight: np.ndarray,
    stream: tuple,
) -> tuple[np.ndarray, dict[str, object]]:
    """The uniform each owner row reads its constituency's knots at.

    The ranked rows are the owners with a positive ``value`` whose ``cell``
    (the assigned constituency) is in England or Wales. They are ranked within
    their cell and ``stratum`` (the geographic clone index): in order of
    value, ties broken by a uniform keyed on the row's ``key``, each row holds
    a slice of its cell's weight as wide as its own weight, and takes a second
    keyed uniform point inside that slice (María's ruling of 17 Nov 2026). So
    a cell's weighted values follow its knots in expectation however few rows
    it holds, and its top row can reach the top of the knots. Geographic clone
    0's rows form the same cells as a one-clone frame's rows, so they take the
    same uniforms, to rounding. A cell whose ranked rows carry no weight gives
    each row an equal slice. Every other row takes an identity-keyed uniform,
    which no caller reads. A row's uniform depends on its own key and its
    cell's rows, never on the table's row order.

    Refused, by name: inputs that do not align; a key that two rows share;
    weights that are not finite or are negative.
    """

    key = np.asarray(key, dtype=object).astype(str)
    cell = np.asarray(cell, dtype=object).astype(str)
    stratum = np.asarray(stratum, dtype=np.int64)
    tenure_type = np.asarray(tenure_type)
    value = np.asarray(value, dtype=float)
    weight = np.asarray(weight, dtype=float)
    count = len(key)
    if not (
        len(cell)
        == len(stratum)
        == len(tenure_type)
        == len(value)
        == len(weight)
        == count
    ):
        raise ValueError("owner_slice_uniforms inputs must align.")
    if len(np.unique(key)) != count:
        raise ValueError("owner_slice_uniforms keys each row on its own key.")
    if not np.isfinite(weight).all() or np.any(weight < 0):
        raise ValueError("owner_slice_uniforms reads finite, non-negative weights.")
    ranked = (
        owner_mask(tenure_type)
        & np.isfinite(value)
        & (value > 0)
        & _england_wales(cell)
    )
    u = np.empty(count, dtype=float)
    u[~ranked] = keyed_uniform(
        stream=stream, keys=[(k, _IDENTITY) for k in key[~ranked]]
    )
    rows = np.flatnonzero(ranked)
    ranked_keys = key[rows]
    tie_break = np.asarray(
        keyed_uniform(stream=stream, keys=[(k, _TIE_BREAK) for k in ranked_keys])
    )
    point = np.asarray(
        keyed_uniform(stream=stream, keys=[(k, _SLICE) for k in ranked_keys])
    )
    _, cell_id = np.unique(cell[rows], return_inverse=True)
    _, key_id = np.unique(ranked_keys, return_inverse=True)
    ranked_stratum = stratum[rows]
    order = np.lexsort((key_id, tie_break, value[rows], ranked_stratum, cell_id))
    boundary = np.ones(len(order), dtype=bool)
    boundary[1:] = (cell_id[order][1:] != cell_id[order][:-1]) | (
        ranked_stratum[order][1:] != ranked_stratum[order][:-1]
    )
    starts = np.flatnonzero(boundary)
    # No ranked row, no cell: a table without an England and Wales owner
    # holding a positive value gives every row its identity uniform.
    ends = np.append(starts[1:], len(order)) if len(order) else starts
    below_one = np.nextafter(1.0, 0.0)
    unweighted = 0
    for begin, end in zip(starts, ends, strict=True):
        members = order[begin:end]
        cell_weight = weight[rows[members]]
        upper = np.cumsum(cell_weight)
        if upper[-1] <= 0:
            cell_weight = np.ones(len(members), dtype=float)
            upper = np.cumsum(cell_weight)
            unweighted += 1
        lower = np.concatenate(([0.0], upper[:-1]))
        u[rows[members]] = np.minimum(
            (lower + point[members] * cell_weight) / upper[-1], below_one
        )
    if np.any(~np.isfinite(u)) or np.any(u < 0) or np.any(u >= 1):
        raise ValueError("Property uniforms must lie in [0, 1).")
    receipt = {
        "ranked_rows": int(len(rows)),
        "cells": int(len(starts)),
        "cells_without_weight": int(unweighted),
        "rank_basis": OWNER_RANK_BASIS,
    }
    return u, receipt


# ----------------------------------------------------------------------------
# Maps


def _england_wales(codes: np.ndarray) -> np.ndarray:
    codes = np.asarray(codes).astype(str)
    return np.char.startswith(codes, "E") | np.char.startswith(codes, "W")


def localise_main_residence_values(
    *,
    u: np.ndarray,
    constituency_code: np.ndarray,
    tenure_type: np.ndarray,
    value: np.ndarray,
    knots: ValueKnots,
) -> tuple[np.ndarray, np.ndarray]:
    """Read owner rows' values off their constituency's knots at ``u``.

    The value read of the retired dense value node, which the spine's WAS
    chain reads its home values through (``area_home_values``, microcosm#931).
    Returns every row's value and the rows it rewrote: the owner-occupied rows
    with a positive value whose constituency is in England or Wales. Every
    other row keeps its value bit for bit. A rewritten row's constituency
    without knots fails closed, by a text that names no constituency: a row's
    constituency is its household's place.
    """
    u = np.asarray(u, dtype=float)
    value = np.asarray(value, dtype=float)
    codes = np.asarray(constituency_code).astype(str)
    target = owner_mask(tenure_type) & (value > 0) & _england_wales(codes)
    new_value = value.copy()
    if not set(codes[target]) <= set(knots.quantiles):
        raise ValueError(
            "No value knots for a constituency an England or Wales owner row is "
            "assigned to: the knots resource carries every constituency the "
            "area draw places owners in."
        )
    for code in sorted(set(codes[target])):
        rows = np.flatnonzero(target & (codes == code))
        new_value[rows] = np.interp(u[rows], knots.grid, knots.quantiles[code])
    if np.any(~np.isfinite(new_value)) or np.any(new_value < 0):
        raise ValueError("Localised home values must be finite and non-negative.")
    return new_value, target
