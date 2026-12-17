"""Toy knots and toy stock cells for the spine's area home values, G8
(microcosm#931, microcosm#1521).

Invented constituencies, MSOAs, counts and values only, read through the
module's own loaders, so a test's resources parse as the committed ones do.
Every value block here is illustrative and says so.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from microcosm.build.uk_runtime.area_home_values import (
    UKAreaHomeValuesResources,
    load_area_home_values_resources,
)
from microcosm.build.uk_runtime.stock_cell_declarations import POOLING

#: An MSOA no toy household is placed in: a block needs one cell, and a test
#: that gives no cells of its own reads every owner off its constituency.
TOY_UNUSED_MSOA = "E02999999"

#: The pooling level of every toy cell's means and knots: its own (MSOA,
#: band) cell. The value block records a level by its index in the declared
#: pooling ladder, as the committed block does.
TOY_CELL_POOLING_LEVEL = POOLING.levels.index("msoa_band")


def toy_knots_payload(
    seats: Mapping[str, Sequence[float]],
    *,
    grid: Sequence[float],
    cap: float,
    basis_year: int = 2024,
) -> dict[str, object]:
    """A knots resource holding ``seats``' quantiles at ``grid``, at the
    constituency level the area home values fall back to."""

    return {
        "schema_version": 1,
        "kind": "uk_high_value_home_value_knots",
        "illustrative": True,
        "grid": list(grid),
        "cap": cap,
        "basis_year": basis_year,
        "inputs_sha256": "toy",
        "method": "toy",
        "levels": {
            "constituency": {
                code: {"quantiles": list(quantiles)}
                for code, quantiles in seats.items()
            }
        },
    }


def toy_cells_payload(
    cells: Mapping[tuple[str, str], Sequence[float]],
    *,
    grid: Sequence[float],
    cap: float,
    private_count: Mapping[tuple[str, str], float] | None = None,
    owner_share: Mapping[tuple[str, str], float] | None = None,
    basis_year: int = 2024,
) -> dict[str, object]:
    """An illustrative stock table value block holding ``cells``' knots at
    ``grid``.

    Each key is an (MSOA, band) cell. Its counts are invented: ten private
    homes, none social, half of them owner-occupied, unless ``private_count``
    or ``owner_share`` say otherwise. Each MSOA sits in one toy authority of
    its nation and each cell in one toy constituency. Without ``cells`` the
    block holds one cell of :data:`TOY_UNUSED_MSOA`.
    """

    entries = dict(cells) or {(TOY_UNUSED_MSOA, "A"): [0.0] * (len(grid) - 1) + [1.0]}
    private_count = dict(private_count or {})
    owner_share = dict(owner_share or {})
    rows = []
    for (msoa, band), knots in entries.items():
        count = float(private_count.get((msoa, band), 10.0))
        # Illustrative homes follow the piecewise-linear quantile curve.
        # Each interval contributes its width times its two endpoints' mean.
        mean = sum(
            (grid[i + 1] - grid[i]) * (knots[i] + knots[i + 1]) / 2
            for i in range(len(grid) - 1)
        )
        rows.append(
            [
                msoa,
                band,
                count,
                count,
                0.0,
                int(count),
                float(owner_share.get((msoa, band), 0.5)),
                mean,
                TOY_CELL_POOLING_LEVEL,
                TOY_CELL_POOLING_LEVEL,
                mean,
            ]
        )
    msoas = sorted({msoa for msoa, _band in entries})
    authority = {msoa: f"{msoa[0]}06999999" for msoa in msoas}
    return {
        "schema_version": 1,
        "kind": "uk_stock_cells_value",
        "illustrative": True,
        "basis_year": basis_year,
        "built_on": "toy",
        "inputs_sha256": "toy",
        "bands": ["A", "B", "C", "D", "E", "F", "G", "H", "I"],
        "columns": [
            "msoa",
            "band",
            "voa_count",
            "private_count",
            "social_count",
            "homes_sold",
            "owner_share_of_private",
            "mean_value",
            "means_level",
            "knots_level",
            "knots_exact_mean",
        ],
        "rows": rows,
        "knots": [list(knots) for knots in entries.values()],
        "knot_grid": list(grid),
        "knot_cap": cap,
        "constituency_shares": {
            "columns": ["row", "constituency", "share"],
            "rows": [
                [row, f"{msoa[0]}14999999", 1.0]
                for row, (msoa, _band) in enumerate(entries)
            ],
        },
        "social": {
            "columns": ["local_authority", "count", "mean_value"],
            "rows": [[code, 0.0, 0.0] for code in sorted(set(authority.values()))],
        },
        "msoas": {
            "columns": ["msoa", "local_authority", "region"],
            "rows": [[msoa, authority[msoa], "toy"] for msoa in msoas],
        },
    }


def toy_area_home_values_resources(
    seats: Mapping[str, Sequence[float]],
    regional_reference: Mapping[str, object],
    *,
    grid: Sequence[float],
    cap: float,
    cells: Mapping[tuple[str, str], Sequence[float]] | None = None,
    cell_grid: Sequence[float] | None = None,
    cell_cap: float | None = None,
    private_count: Mapping[tuple[str, str], float] | None = None,
    owner_share: Mapping[tuple[str, str], float] | None = None,
) -> UKAreaHomeValuesResources:
    """The area home values' three resources: ``cells``' illustrative value
    block, ``seats``' toy knots and ``regional_reference``, from their JSON
    bytes.

    The cells take ``cell_grid`` and ``cell_cap`` where given, else the
    knots' own. Without ``cells`` no toy household reads a cell, so every
    owner reads its constituency, as method v2 read it.
    """

    return load_area_home_values_resources(
        cells=json.dumps(
            toy_cells_payload(
                cells or {},
                grid=cell_grid if cell_grid is not None else grid,
                cap=cell_cap if cell_cap is not None else cap,
                private_count=private_count,
                owner_share=owner_share,
            )
        ).encode(),
        knots=json.dumps(toy_knots_payload(seats, grid=grid, cap=cap)).encode(),
        regional_reference=json.dumps(regional_reference).encode(),
    )
