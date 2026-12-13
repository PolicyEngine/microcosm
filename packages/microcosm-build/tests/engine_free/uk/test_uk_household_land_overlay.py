"""The household main-home land overlay (microcosm#1521, workstream 4).

Every test but the last group reads synthetic stock cells and invented
households only: the codes in ``_SYNTHETIC_*`` are illustrative and name no
real area. The last group reads the committed stock cell resources to check
that the overlay reads the rank bins and the cost level as the builder wrote
them; it asserts identities between committed files and states no figure.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build import residual_land
from microcosm.build.uk_runtime import household_land_overlay as overlay
from microcosm.build.uk_runtime import stock_cells
from microcosm.build.uk_runtime.property_localisation import SLICE_POINT_COLUMN

_BINS = 10
#: Synthetic MSOAs, with the region code each sits in. Illustrative only.
_SYNTHETIC_MSOAS = {
    "E02999901": "E12000007",
    "E02999902": "E12000007",
    "E02999903": "E12000001",
    "W02999904": "W92000004",
}
#: The FRS region of each synthetic region code.
_FRS_REGION = {"E12000007": "LONDON", "E12000001": "NORTH_EAST", "W92000004": "WALES"}
_OWNER_TENURES = ("OWNED_OUTRIGHT", "OWNED_WITH_MORTGAGE")
_OTHER_TENURES = ("RENT_PRIVATELY", "RENT_FROM_COUNCIL", "RENT_FROM_HA")


# ----------------------------------------------------------------------------
# Synthetic stock cells


def _synthetic_blocks(
    cells: list[dict], *, kappa: float
) -> tuple[stock_cells.StockCellValues, stock_cells.StockCellStructure]:
    """A value and a structure block from synthetic cells.

    Each cell carries an MSOA, a band, a private count, an owner share, a
    mean value, a unit cost and ten bins of value and cost (NaN for an empty
    bin). Land per home is the builder's: ``max(0, mean − κ × unit cost)``.
    """

    msoa = np.array([cell["msoa"] for cell in cells])
    band = np.array([cell["band"] for cell in cells])
    private = np.array([cell["private"] for cell in cells], dtype=float)
    mean_value = np.array([cell["mean_value"] for cell in cells], dtype=float)
    unit_cost = np.array([cell["unit_cost"] for cell in cells], dtype=float)
    value = stock_cells.StockCellValues(
        msoa=msoa,
        band=band,
        voa_count=private,
        private_count=private,
        social_count=np.zeros(len(cells)),
        homes_sold=np.full(len(cells), 100, dtype=np.int64),
        owner_share=np.array([cell["owner_share"] for cell in cells], dtype=float),
        mean_value=mean_value,
        knots=np.zeros((len(cells), 3)),
        knot_grid=np.array([0.0, 0.5, 1.0]),
        knot_cap=20_000_000.0,
        seat_rows=np.arange(len(cells), dtype=np.int64),
        seat_codes=np.array(["E14999999"] * len(cells)),
        seat_shares=np.ones(len(cells)),
        social={},
        msoa_authority={code: "E09999999" for code in _SYNTHETIC_MSOAS},
        msoa_region=dict(_SYNTHETIC_MSOAS),
        inputs_sha256="synthetic",
        digest="synthetic-value-block",
        means_level=(
            np.array([cell["means_level"] for cell in cells], dtype=np.int64)
            if all("means_level" in cell for cell in cells)
            else None
        ),
        knots_level=(
            np.array([cell["knots_level"] for cell in cells], dtype=np.int64)
            if all("knots_level" in cell for cell in cells)
            else None
        ),
    )
    structure = stock_cells.StockCellStructure(
        floor_area=np.full(len(cells), 80.0),
        retained_share=np.full(len(cells), 0.6),
        unit_cost=unit_cost,
        land_per_home=residual_land.land_per_unit(mean_value, unit_cost, kappa),
        social={},
        kappa=kappa,
        level_status="synthetic",
        value_block_sha256="synthetic-value-block",
        digest="synthetic-structure-block",
        value_by_rank_bin=np.array([cell["value_bins"] for cell in cells], dtype=float),
        unit_cost_by_rank_bin=np.array(
            [cell["cost_bins"] for cell in cells], dtype=float
        ),
    )
    return value, structure


@st.composite
def _cells(
    draw, *, all_bins_filled: bool = False, positive_owners: bool = False
) -> tuple[list[dict], float]:
    keys = draw(
        st.lists(
            st.tuples(
                st.sampled_from(sorted(_SYNTHETIC_MSOAS)), st.sampled_from("ABCDEFGH")
            ),
            min_size=1,
            max_size=6,
            unique=True,
        )
    )
    kappa = draw(st.floats(0.4, 1.6))
    # One cell in each synthetic region first, so every region has a land share.
    keys = [("E02999901", "H"), ("E02999903", "H"), ("W02999904", "I"), *keys]
    cells = []
    for msoa, band in keys:
        bin_values = np.sort(
            np.array(
                draw(st.lists(st.floats(20_000, 4_000_000), min_size=10, max_size=10))
            )
        )
        bin_costs = np.array(
            draw(st.lists(st.floats(0, 600_000), min_size=10, max_size=10))
        )
        if not all_bins_filled:
            empty = draw(st.lists(st.booleans(), min_size=10, max_size=10))
            bin_values = np.where(empty, np.nan, bin_values)
            bin_costs = np.where(empty, np.nan, bin_costs)
        cells.append(
            {
                "msoa": msoa,
                "band": band
                if not msoa.startswith("W")
                else draw(st.sampled_from("ABCDEFGHI")),
                "private": draw(st.floats(2.5, 5_000)),
                "owner_share": draw(
                    st.floats(0.05, 1.0) if positive_owners else st.floats(0.0, 1.0)
                ),
                "mean_value": draw(st.floats(20_000, 4_000_000)),
                "unit_cost": draw(st.floats(0, 600_000)),
                "value_bins": bin_values,
                "cost_bins": bin_costs,
            }
        )
    # A Welsh band may repeat an English one's key only within its own MSOA.
    seen, unique = set(), []
    for cell in cells:
        if (cell["msoa"], cell["band"]) not in seen:
            seen.add((cell["msoa"], cell["band"]))
            unique.append(cell)
    return unique, kappa


def _households(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tenure_type": [row["tenure"] for row in rows],
            "region": [row["region"] for row in rows],
            "msoa_code": [row["msoa"] for row in rows],
            "council_tax_band": [row["band"] for row in rows],
            "council_tax_band_observed": [row.get("observed", True) for row in rows],
            "main_residence_value": [row["value"] for row in rows],
            SLICE_POINT_COLUMN: [row["rank"] for row in rows],
        },
        index=pd.Index([f"h{i}" for i in range(len(rows))], name="household_id"),
    )


@st.composite
def _households_for(draw, cells: list[dict]) -> pd.DataFrame:
    """Invented households: owners and renters in the cells, in a band with
    no cell, with no area, and outside England and Wales, some with a band
    the survey does not give. A row the area home values would read at its
    cell carries a rank in [0, 1]; any other row may carry none, or one
    outside it, since the overlay must not read it there."""

    rows = []
    for _ in range(draw(st.integers(1, 25))):
        kind = draw(st.sampled_from(["cell", "cell", "cell", "no_cell", "outside"]))
        read_at_cell = False
        observed = draw(st.sampled_from([True, True, True, False]))
        if kind == "cell":
            cell = draw(st.sampled_from(cells))
            msoa, band = cell["msoa"], cell["band"]
            region = _FRS_REGION[_SYNTHETIC_MSOAS[msoa]]
            read_at_cell = observed and cell["private"] * cell["owner_share"] > 0
        elif kind == "no_cell":
            msoa = draw(st.sampled_from([*sorted(_SYNTHETIC_MSOAS), "", "E02999999"]))
            band = "Z"
            region = draw(st.sampled_from(sorted(set(_FRS_REGION.values()))))
        else:
            msoa, band = "S02999999", "C"
            region = draw(st.sampled_from(["SCOTLAND", "NORTHERN_IRELAND"]))
        rank = st.floats(0.0, 1.0)
        if not read_at_cell:
            rank = st.one_of(rank, st.just(float("nan")), st.floats(1.5, 3.0))
        rows.append(
            {
                "tenure": draw(st.sampled_from(_OWNER_TENURES + _OTHER_TENURES)),
                "region": region,
                "msoa": msoa,
                "band": band,
                "observed": observed,
                "value": draw(st.one_of(st.just(0.0), st.floats(1.0, 5_000_000))),
                "rank": draw(rank),
            }
        )
    return _households(rows)


def _g8_key_source(households: pd.DataFrame, cells: list[dict]) -> np.ndarray:
    """The source the area home values' key rule (G8 v3, ``home_value_keys``
    on microcosm#1521's key change) gives each row, written out apart from
    the module: the cell where the band is observed and the cell holds owner
    homes, else the first reason that holds, the band's first."""

    owner_homes = {
        (cell["msoa"], cell["band"]): cell["private"] * cell["owner_share"]
        for cell in cells
    }
    out = []
    for msoa, band, observed in zip(
        households["msoa_code"],
        households["council_tax_band"],
        households["council_tax_band_observed"],
        strict=True,
    ):
        if not observed:
            out.append(overlay.SOURCE_BAND_NOT_OBSERVED)
        elif (msoa, band) not in owner_homes:
            out.append(overlay.SOURCE_CELL_MISSING)
        elif not owner_homes[(msoa, band)] > 0:
            out.append(overlay.SOURCE_CELL_WITHOUT_OWNER_HOMES)
        else:
            out.append(overlay.SOURCE_CELL)
    return np.array(out, dtype=object)


# ----------------------------------------------------------------------------
# Invariants


@settings(max_examples=120, deadline=None)
@given(data=st.data())
def test_land_is_never_negative_and_never_exceeds_home_value(data) -> None:
    cells, kappa = data.draw(_cells())
    households = data.draw(_households_for(cells))
    result = overlay.main_residence_land(
        households, overlay.overlay_cells(*_synthetic_blocks(cells, kappa=kappa))
    ).frame
    value = households["main_residence_value"].to_numpy()
    for column in (overlay.LAND_COLUMN, overlay.LAND_AT_RANK_COLUMN):
        land = result[column].to_numpy()
        assert np.all(land >= 0.0), column
        assert np.all(land <= value), column
    share = result[overlay.LAND_SHARE_COLUMN].to_numpy()
    assert np.all((share >= 0.0) & (share <= 1.0))


@settings(max_examples=120, deadline=None)
@given(data=st.data())
def test_the_result_does_not_depend_on_row_order(data) -> None:
    cells, kappa = data.draw(_cells())
    households = data.draw(_households_for(cells))
    shares = overlay.overlay_cells(*_synthetic_blocks(cells, kappa=kappa))
    order = data.draw(st.permutations(range(len(households))))
    first = overlay.main_residence_land(households, shares)
    shuffled = overlay.main_residence_land(households.iloc[list(order)], shares)
    pd.testing.assert_frame_equal(shuffled.frame.loc[first.frame.index], first.frame)
    assert shuffled.summary == first.summary


@settings(max_examples=120, deadline=None)
@given(data=st.data())
def test_only_england_and_wales_owners_with_a_home_value_get_land(data) -> None:
    cells, kappa = data.draw(_cells())
    households = data.draw(_households_for(cells))
    result = overlay.main_residence_land(
        households, overlay.overlay_cells(*_synthetic_blocks(cells, kappa=kappa))
    )
    frame = result.frame
    source = frame[overlay.SOURCE_COLUMN].astype(str)
    owner = households["tenure_type"].isin(_OWNER_TENURES)
    outside = households["region"].isin(["SCOTLAND", "NORTHERN_IRELAND"])
    positive = households["main_residence_value"] > 0
    assert (source[outside] == overlay.SOURCE_OUTSIDE_ENGLAND_WALES).all()
    assert (source[~outside & ~owner] == overlay.SOURCE_NOT_OWNER).all()
    assert (source[~outside & owner & ~positive] == overlay.SOURCE_NO_HOME_VALUE).all()
    looked_up = ~outside & owner & positive
    assert (
        source[looked_up].isin([overlay.SOURCE_CELL, *overlay.REGION_SOURCES]).all()
    )
    for column in (overlay.LAND_COLUMN, overlay.LAND_AT_RANK_COLUMN):
        assert (frame.loc[~looked_up, column] == 0.0).all(), column
    # Outside England and Wales the overlay states nothing, so the engine's own
    # fallback applies there rather than a zero.
    assert overlay.SOURCE_OUTSIDE_ENGLAND_WALES not in overlay.COVERED_SOURCES
    assert set(overlay.SOURCES) - overlay.COVERED_SOURCES == {
        overlay.SOURCE_OUTSIDE_ENGLAND_WALES
    }
    assert sum(result.summary.rows_by_source.values()) == len(households)
    assert result.summary.method == overlay.METHOD_VERSION


@settings(max_examples=120, deadline=None)
@given(data=st.data())
def test_the_cell_is_read_on_g8s_key_rule_and_its_rank_only_there(data) -> None:
    """An England and Wales owner reads its cell exactly where the area home
    values read its home value at the cell; every other owner takes its
    region's share, flagged with G8's reason, and its rank, a point in its
    constituency or none, is never read: the frame gives such rows ranks
    outside [0, 1] and NaN, which the overlay would refuse on a cell row."""

    cells, kappa = data.draw(_cells())
    households = data.draw(_households_for(cells))
    shares = overlay.overlay_cells(*_synthetic_blocks(cells, kappa=kappa))
    result = overlay.main_residence_land(households, shares)
    frame = result.frame
    source = frame[overlay.SOURCE_COLUMN].astype(str).to_numpy(dtype=object)
    owner = households["tenure_type"].isin(_OWNER_TENURES).to_numpy()
    outside = households["region"].isin(["SCOTLAND", "NORTHERN_IRELAND"]).to_numpy()
    looked_up = ~outside & owner & (households["main_residence_value"] > 0).to_numpy()
    expected = _g8_key_source(households, cells)
    assert list(source[looked_up]) == list(expected[looked_up])
    off_cell = source != overlay.SOURCE_CELL
    assert (frame[overlay.RANK_BIN_COLUMN].to_numpy()[off_cell] == -1).all()
    region = looked_up & off_cell
    assert np.array_equal(
        frame[overlay.LAND_COLUMN].to_numpy()[region],
        frame[overlay.LAND_AT_RANK_COLUMN].to_numpy()[region],
    )
    for name in overlay.SOURCES:
        assert result.summary.rows_by_source[name] == int(np.sum(source == name))


@settings(max_examples=120, deadline=None)
@given(data=st.data())
def test_a_cells_weighted_land_is_its_land_when_weights_reproduce_its_count(
    data,
) -> None:
    """Owners whose weights sum to the cell's owner-occupied count, and whose
    values average to its mean value at those weights, carry the cell's land:
    count × land per home. Weighted land is the land share × weighted value,
    so in general its gap from the cell's land is the values' gap."""

    cells, kappa = data.draw(_cells(positive_owners=True))
    value_block, structure = _synthetic_blocks(cells, kappa=kappa)
    shares = overlay.overlay_cells(value_block, structure)
    for i, cell in enumerate(cells):
        count = cell["private"] * cell["owner_share"]
        size = data.draw(st.integers(1, 12))
        weights = np.array(
            data.draw(st.lists(st.floats(0.01, 10.0), min_size=size, max_size=size))
        )
        weights *= count / weights.sum() if count > 0 else 0.0
        values = np.array(
            data.draw(st.lists(st.floats(0.05, 5.0), min_size=size, max_size=size))
        )
        if count > 0:
            values *= cell["mean_value"] * count / float(np.sum(weights * values))
        else:
            values *= cell["mean_value"]
        rows = [
            {
                "tenure": "OWNED_OUTRIGHT",
                "region": _FRS_REGION[_SYNTHETIC_MSOAS[cell["msoa"]]],
                "msoa": cell["msoa"],
                "band": cell["band"],
                "value": float(v),
                "rank": data.draw(st.floats(0.0, 1.0)),
            }
            for v in values
        ]
        frame = overlay.main_residence_land(_households(rows), shares).frame
        assert (frame[overlay.SOURCE_COLUMN] == overlay.SOURCE_CELL).all()
        land = frame[overlay.LAND_COLUMN].to_numpy()
        assert float(np.sum(weights * land)) == pytest.approx(
            count * structure.land_per_home[i], rel=1e-9, abs=1e-6
        )
        assert float(np.sum(weights * land)) == pytest.approx(
            shares.land_share[i] * float(np.sum(weights * values)), rel=1e-12, abs=1e-6
        )


@settings(max_examples=120, deadline=None)
@given(data=st.data())
def test_land_at_the_rank_sums_to_the_builders_land_at_the_rank(data) -> None:
    """In a cell whose deciles are all filled, owners spread evenly over the
    deciles, each decile's weight a tenth of the cell's count and its values
    averaging to the decile's mean value, carry the builder's land at the
    rank: count × the residual read at each decile and averaged
    (``residual_land.residual_along_rank``). Where some deciles are empty the
    totals differ: the builder averages the filled deciles alone, while the
    overlay reads an empty decile's nearest filled one."""

    cells, kappa = data.draw(_cells(all_bins_filled=True, positive_owners=True))
    value_block, structure = _synthetic_blocks(cells, kappa=kappa)
    shares = overlay.overlay_cells(value_block, structure)
    builder = residual_land.residual_along_rank(
        structure.value_by_rank_bin,
        structure.unit_cost_by_rank_bin,
        np.ones_like(structure.value_by_rank_bin),
        kappa,
    )
    for i, cell in enumerate(cells):
        count = cell["private"] * cell["owner_share"]
        rows, weights = [], []
        for decile in range(_BINS):
            per = data.draw(st.integers(1, 3))
            spread = np.array(
                data.draw(st.lists(st.floats(0.5, 2.0), min_size=per, max_size=per))
            )
            values = spread * cell["value_bins"][decile] * per / spread.sum()
            for v in values:
                rows.append(
                    {
                        "tenure": "OWNED_WITH_MORTGAGE",
                        "region": _FRS_REGION[_SYNTHETIC_MSOAS[cell["msoa"]]],
                        "msoa": cell["msoa"],
                        "band": cell["band"],
                        "value": float(v),
                        "rank": (decile + data.draw(st.floats(0.001, 0.999))) / _BINS,
                    }
                )
                weights.append(count / _BINS / per)
        result = overlay.main_residence_land(_households(rows), shares)
        assert (result.frame[overlay.SOURCE_COLUMN] == overlay.SOURCE_CELL).all()
        land = result.frame[overlay.LAND_AT_RANK_COLUMN].to_numpy()
        assert float(np.sum(np.array(weights) * land)) == pytest.approx(
            count * builder[i], rel=1e-9, abs=1e-6
        )
        assert result.summary.rank_bin_moved == 0


@settings(max_examples=60, deadline=None)
@given(data=st.data())
def test_an_owner_with_no_cell_takes_its_regions_land_share_and_is_flagged(
    data,
) -> None:
    cells, kappa = data.draw(_cells())
    value_block, structure = _synthetic_blocks(cells, kappa=kappa)
    shares = overlay.overlay_cells(value_block, structure)
    owners = value_block.private_count * value_block.owner_share
    region_of_cell = np.array([_SYNTHETIC_MSOAS[m] for m in value_block.msoa])
    for code in set(region_of_cell):
        mask = region_of_cell == code
        land = float(np.sum((owners * structure.land_per_home)[mask]))
        stock = float(np.sum((owners * value_block.mean_value)[mask]))
        expected = min(land / stock, 1.0) if stock > 0 else 0.0
        assert shares.region_land_share[code] == pytest.approx(expected, rel=1e-12)
    msoa = data.draw(st.sampled_from(sorted(_SYNTHETIC_MSOAS)))
    region = _SYNTHETIC_MSOAS[msoa]
    if region not in shares.region_land_share:
        return
    households = _households(
        [
            # A known MSOA with no cell in the band reads its MSOA's region;
            # an unknown MSOA reads the household's own region.
            {
                "tenure": "OWNED_OUTRIGHT",
                "region": _FRS_REGION[region],
                "msoa": msoa,
                "band": "Z",
                "value": 300_000.0,
                "rank": float("nan"),
            },
            {
                "tenure": "OWNED_OUTRIGHT",
                "region": _FRS_REGION[region],
                "msoa": "",
                "band": "C",
                "value": 300_000.0,
                "rank": float("nan"),
            },
        ]
    )
    result = overlay.main_residence_land(households, shares)
    frame = result.frame
    assert (frame[overlay.SOURCE_COLUMN] == overlay.SOURCE_CELL_MISSING).all()
    expected = shares.region_land_share[region] * 300_000.0
    assert frame[overlay.LAND_COLUMN].tolist() == pytest.approx([expected, expected])
    assert frame[overlay.LAND_AT_RANK_COLUMN].tolist() == pytest.approx(
        [expected, expected]
    )
    assert (frame[overlay.RANK_BIN_COLUMN] == -1).all()
    assert result.summary.rows_by_source[overlay.SOURCE_CELL_MISSING] == 2


# ----------------------------------------------------------------------------
# The rank, the level and the refusals


def _one_cell(
    value_bins, cost_bins, *, kappa=1.0, mean_value=400_000.0, unit_cost=100_000.0
):
    return _synthetic_blocks(
        [
            {
                "msoa": "E02999901",
                "band": "C",
                "private": 100.0,
                "owner_share": 0.6,
                "mean_value": mean_value,
                "unit_cost": unit_cost,
                "value_bins": value_bins,
                "cost_bins": cost_bins,
            }
        ],
        kappa=kappa,
    )


def _owner(rank: float, value: float = 250_000.0) -> dict:
    return {
        "tenure": "OWNED_OUTRIGHT",
        "region": "LONDON",
        "msoa": "E02999901",
        "band": "C",
        "value": value,
        "rank": rank,
    }


def test_the_rank_reads_its_decile_and_an_empty_decile_reads_the_nearest() -> None:
    values = np.linspace(100_000.0, 1_000_000.0, _BINS)
    costs = np.full(_BINS, 50_000.0)
    empty = [3, 4, 6, 9]
    values[empty] = np.nan
    costs[empty] = np.nan
    shares = overlay.overlay_cells(*_one_cell(values, costs))
    # Ranks 0.35 and 0.45 fall in the empty deciles 3 and 4, whose nearest
    # filled deciles are 2 and 5. Rank 0.65 falls in decile 6, as near 5 as 7,
    # and reads the lower, 5. Ranks 0.999 and 1 read decile 9, empty, so 8.
    ranks = [0.0, 0.25, 0.35, 0.45, 0.65, 0.999, 1.0]
    result = overlay.main_residence_land(
        _households([_owner(r) for r in ranks]), shares
    )
    read = [0, 2, 2, 5, 5, 8, 8]
    assert result.frame[overlay.RANK_BIN_COLUMN].tolist() == read
    expected = [(values[d] - 50_000.0) / values[d] * 250_000.0 for d in read]
    assert result.frame[overlay.LAND_AT_RANK_COLUMN].tolist() == pytest.approx(expected)
    assert result.summary.rank_bin_moved == 5
    assert result.summary.rank_cell_unbinned == 0


def test_a_cell_with_no_filled_decile_reads_its_central_share_at_the_rank() -> None:
    empty = np.full(_BINS, np.nan)
    shares = overlay.overlay_cells(*_one_cell(empty, empty))
    result = overlay.main_residence_land(_households([_owner(0.5)]), shares)
    frame = result.frame
    assert (
        frame[overlay.LAND_AT_RANK_COLUMN].iloc[0] == frame[overlay.LAND_COLUMN].iloc[0]
    )
    assert frame[overlay.LAND_COLUMN].iloc[0] == pytest.approx(
        (400_000.0 - 100_000.0) / 400_000.0 * 250_000.0
    )
    assert frame[overlay.RANK_BIN_COLUMN].iloc[0] == -1
    assert result.summary.rank_cell_unbinned == 1


def test_another_cost_level_recomputes_the_land_as_the_builder_does() -> None:
    bins = np.linspace(100_000.0, 1_000_000.0, _BINS)
    costs = np.full(_BINS, 200_000.0)
    value_block, structure = _one_cell(bins, costs, kappa=0.8)
    central = overlay.overlay_cells(value_block, structure)
    assert central.kappa == 0.8
    assert central.land_per_home.tolist() == structure.land_per_home.tolist()
    at_one = overlay.overlay_cells(value_block, structure, kappa=1.0)
    assert at_one.kappa == 1.0
    assert at_one.land_per_home[0] == pytest.approx(400_000.0 - 100_000.0)
    assert at_one.land_share_by_rank_bin[0].tolist() == pytest.approx(
        (np.maximum(0.0, bins - costs) / bins).tolist()
    )


def test_the_flat_land_per_home_above_a_value_is_counted_not_capped() -> None:
    bins = np.linspace(100_000.0, 1_000_000.0, _BINS)
    shares = overlay.overlay_cells(*_one_cell(bins, np.zeros(_BINS)))
    # Land per home is 300,000; the first owner's home is worth less than that,
    # and the third's exactly that, which a cap at the value would not cut.
    result = overlay.main_residence_land(
        _households(
            [_owner(0.5, 200_000.0), _owner(0.5, 900_000.0), _owner(0.5, 300_000.0)]
        ),
        shares,
    )
    assert shares.land_per_home[0] == 300_000.0
    assert result.summary.flat_land_above_value == 1
    land = result.frame[overlay.LAND_COLUMN].to_numpy()
    assert land.tolist() == pytest.approx(
        [0.75 * 200_000.0, 0.75 * 900_000.0, 0.75 * 300_000.0]
    )


def _two_regions(*, kappa: float = 0.8, levels: bool = False):
    """Three synthetic London cells, one without owner homes, and one North
    East cell, every unit cost 100,000. London's owner homes are 60 at a
    400,000 mean and 40 at 150,000, so its land share, 22/30 at κ = 0.8 and
    20/30 at κ = 1, differs from its cells'; the North East's 25 owner homes
    at 200,000 give it 0.6 and 0.5."""

    def cell(msoa, band, owner_share, mean_value, private, means, knots):
        out = {
            "msoa": msoa,
            "band": band,
            "private": private,
            "owner_share": owner_share,
            "mean_value": mean_value,
            "unit_cost": 100_000.0,
            "value_bins": np.linspace(0.5, 1.5, _BINS) * mean_value,
            "cost_bins": np.full(_BINS, 100_000.0),
        }
        if levels:
            out.update(means_level=means, knots_level=knots)
        return out

    return _synthetic_blocks(
        [
            cell("E02999901", "C", 0.6, 400_000.0, 100.0, 0, 0),
            cell("E02999901", "D", 0.0, 500_000.0, 10.0, 0, 1),
            cell("E02999902", "B", 1.0, 150_000.0, 40.0, 0, 0),
            cell("E02999903", "C", 0.5, 200_000.0, 50.0, 1, 2),
        ],
        kappa=kappa,
    )


def _row(msoa, band, *, observed=True, region="LONDON", rank=0.95, value=250_000.0):
    return {
        "tenure": "OWNED_WITH_MORTGAGE",
        "region": region,
        "msoa": msoa,
        "band": band,
        "observed": observed,
        "value": value,
        "rank": rank,
    }


def test_an_owner_g8_does_not_read_at_its_cell_takes_its_regions_share() -> None:
    """The area home values read an owner's home at its cell only where its
    band is observed and the cell holds owner homes; elsewhere its slice
    point is a point in its constituency. The overlay then reads neither the
    cell nor the rank, whatever the point, and flags the first reason."""

    shares = overlay.overlay_cells(*_two_regions())
    assert shares.region_land_share["E12000007"] == pytest.approx(22 / 30)
    rows = [
        # A drawn band whose cell exists, with a point a cell decile would read.
        _row("E02999901", "C", observed=False, rank=0.95),
        # The cell holds no owner-occupied home.
        _row("E02999901", "D", rank=float("nan")),
        # No cell for the band.
        _row("E02999901", "Z", rank=5.0),
        # A drawn band without a cell: the band's reason comes first.
        _row("E02999901", "Z", observed=False, rank=-1.0),
        # Read at its cell, in its top decile.
        _row("E02999901", "C", rank=0.95),
    ]
    result = overlay.main_residence_land(_households(rows), shares)
    frame = result.frame
    assert frame[overlay.SOURCE_COLUMN].astype(str).tolist() == [
        overlay.SOURCE_BAND_NOT_OBSERVED,
        overlay.SOURCE_CELL_WITHOUT_OWNER_HOMES,
        overlay.SOURCE_CELL_MISSING,
        overlay.SOURCE_BAND_NOT_OBSERVED,
        overlay.SOURCE_CELL,
    ]
    assert frame[overlay.RANK_BIN_COLUMN].tolist() == [-1, -1, -1, -1, 9]
    regional = 22 / 30 * 250_000.0
    assert frame[overlay.LAND_COLUMN].tolist() == pytest.approx(
        [regional] * 4 + [(400_000.0 - 80_000.0) / 400_000.0 * 250_000.0]
    )
    top = np.linspace(0.5, 1.5, _BINS)[-1] * 400_000.0
    assert frame[overlay.LAND_AT_RANK_COLUMN].tolist() == pytest.approx(
        [regional] * 4 + [(top - 80_000.0) / top * 250_000.0]
    )
    counts = result.summary.rows_by_source
    assert counts[overlay.SOURCE_CELL] == 1
    assert counts[overlay.SOURCE_BAND_NOT_OBSERVED] == 2
    assert counts[overlay.SOURCE_CELL_MISSING] == 1
    assert counts[overlay.SOURCE_CELL_WITHOUT_OWNER_HOMES] == 1
    assert set(overlay.REGION_SOURCES) <= overlay.COVERED_SOURCES


def test_a_fallback_reads_its_msoas_region_and_its_own_only_without_one() -> None:
    """A North East household assigned a London MSOA with no cell for its band
    reads London's share; one with an MSOA the table does not know reads the
    North East's."""

    shares = overlay.overlay_cells(*_two_regions())
    london = shares.region_land_share["E12000007"]
    north_east = shares.region_land_share["E12000001"]
    assert london == pytest.approx(22 / 30) and north_east == pytest.approx(0.6)
    rows = [
        _row("E02999901", "Z", region="NORTH_EAST"),
        _row("E02999901", "C", region="NORTH_EAST", observed=False),
        _row("E02999999", "C", region="NORTH_EAST"),
        _row("", "C", region="LONDON", observed=False),
    ]
    frame = overlay.main_residence_land(_households(rows), shares).frame
    assert frame[overlay.LAND_SHARE_COLUMN].tolist() == pytest.approx(
        [london, london, north_east, london]
    )


def test_region_shares_follow_a_cost_level_override() -> None:
    """At κ = 1 each region's share is its owner-occupied cells' land at κ = 1
    over their value, and a fallback row's land reads it."""

    value_block, structure = _two_regions(kappa=0.8)
    at_one = overlay.overlay_cells(value_block, structure, kappa=1.0)
    owners = value_block.private_count * value_block.owner_share
    land = owners * np.maximum(0.0, value_block.mean_value - structure.unit_cost)
    stock = owners * value_block.mean_value
    for code in ("E12000007", "E12000001"):
        mask = np.array([_SYNTHETIC_MSOAS[m] == code for m in value_block.msoa])
        assert at_one.region_land_share[code] == pytest.approx(
            land[mask].sum() / stock[mask].sum(), rel=1e-12
        )
    assert at_one.region_land_share["E12000007"] == pytest.approx(20 / 30)
    assert at_one.region_land_share["E12000001"] == pytest.approx(0.5)
    frame = overlay.main_residence_land(
        _households([_row("E02999903", "Z", region="NORTH_EAST")]), at_one
    ).frame
    assert frame[overlay.LAND_COLUMN].iloc[0] == pytest.approx(0.5 * 250_000.0)
    assert frame[overlay.LAND_AT_RANK_COLUMN].iloc[0] == pytest.approx(
        0.5 * 250_000.0
    )


def test_rows_whose_cell_reads_its_ranks_and_knots_from_two_pools_are_counted() -> (
    None
):
    rows = [
        _row("E02999901", "C"),
        _row("E02999903", "C", region="NORTH_EAST"),
        _row("E02999903", "C", region="NORTH_EAST", rank=0.1),
        # Not read at its cell, so not counted.
        _row("E02999903", "C", region="NORTH_EAST", observed=False),
    ]
    with_levels = overlay.main_residence_land(
        _households(rows), overlay.overlay_cells(*_two_regions(levels=True))
    )
    assert with_levels.summary.rank_pool_differs == 2
    without = overlay.main_residence_land(
        _households(rows), overlay.overlay_cells(*_two_regions())
    )
    assert without.summary.rank_pool_differs is None


@pytest.mark.parametrize(
    "observed",
    [
        pd.Series(["yes"], dtype=object),
        pd.Series([1], dtype=np.int64),
        pd.Series([pd.NA], dtype="boolean"),
    ],
)
def test_a_band_observed_column_that_is_not_complete_and_boolean_is_refused(
    observed,
) -> None:
    households = _households([_row("E02999901", "C")])
    households["council_tax_band_observed"] = observed.to_numpy()
    if isinstance(observed.dtype, pd.BooleanDtype):
        households["council_tax_band_observed"] = observed.array
    with pytest.raises(ValueError, match="complete boolean column"):
        overlay.main_residence_land(
            households, overlay.overlay_cells(*_two_regions())
        )


@pytest.mark.parametrize("rank", [float("nan"), -0.01, 1.01])
def test_a_matched_owner_without_a_rank_in_the_unit_interval_is_refused(rank) -> None:
    bins = np.linspace(100_000.0, 1_000_000.0, _BINS)
    shares = overlay.overlay_cells(*_one_cell(bins, np.zeros(_BINS)))
    with pytest.raises(ValueError, match="must lie in"):
        overlay.main_residence_land(_households([_owner(rank)]), shares)


def test_missing_columns_and_misaligned_blocks_are_refused() -> None:
    bins = np.linspace(100_000.0, 1_000_000.0, _BINS)
    value_block, structure = _one_cell(bins, np.zeros(_BINS))
    shares = overlay.overlay_cells(value_block, structure)
    for column in ("msoa_code", "council_tax_band_observed"):
        with pytest.raises(ValueError, match="needs the columns"):
            overlay.main_residence_land(
                _households([_owner(0.5)]).drop(columns=[column]), shares
            )
    with pytest.raises(ValueError, match="another value block"):
        overlay.overlay_cells(
            value_block, replace(structure, value_block_sha256="other")
        )
    with pytest.raises(ValueError, match="no rank bins"):
        overlay.overlay_cells(value_block, replace(structure, value_by_rank_bin=None))


# ----------------------------------------------------------------------------
# With policyengine-uk#2688's formula: each home's land counted once


def _household_land_value_2688(
    intensity, main, other_residential, non_residential, other_property, owned_land
):
    """A stand-in for ``household_land_value`` on policyengine-uk#2688 (head
    329f05cd, open): the regional land intensity × (residential property,
    which is the main residence plus other residential property, +
    non-residential property + other real estate), plus ``owned_land``."""

    return (
        intensity * (main + other_residential + non_residential + other_property)
        + owned_land
    )


def _household_land_value_with_input(
    intensity,
    main,
    other_residential,
    non_residential,
    other_property,
    owned_land,
    main_residence_land_value,
    covered,
):
    """The plan's engine change on top of #2688: where the overlay covers a
    household, ``main_residence_land_value`` replaces the main-home part
    alone; the rest of #2688's formula stands."""

    main_part = np.where(covered, main_residence_land_value, intensity * main)
    return (
        main_part
        + intensity * (other_residential + non_residential + other_property)
        + owned_land
    )


@settings(max_examples=120, deadline=None)
@given(data=st.data())
def test_the_main_home_and_the_other_property_part_count_each_homes_land_once(
    data,
) -> None:
    """Awaits policyengine-uk#2688: re-point it at the engine's formula once
    that and the input land. Each home's land enters the total once: the main
    home through the overlay where it covers the household and through the
    regional intensity elsewhere, every other property through the intensity,
    and owned land at its value."""

    cells, kappa = data.draw(_cells())
    households = data.draw(_households_for(cells))
    frame = overlay.main_residence_land(
        households, overlay.overlay_cells(*_synthetic_blocks(cells, kappa=kappa))
    ).frame
    rows = len(households)

    def amounts():
        return np.array(
            data.draw(st.lists(st.floats(0, 2_000_000), min_size=rows, max_size=rows))
        )

    intensity = np.array(
        data.draw(st.lists(st.floats(0.3, 0.9), min_size=rows, max_size=rows))
    )
    main = households["main_residence_value"].to_numpy()
    other_residential, non_residential, other_property, owned_land = (
        amounts(),
        amounts(),
        amounts(),
        amounts(),
    )
    covered = frame[overlay.SOURCE_COLUMN].isin(overlay.COVERED_SOURCES).to_numpy()
    main_land = frame[overlay.LAND_COLUMN].to_numpy()
    engine = _household_land_value_2688(
        intensity, main, other_residential, non_residential, other_property, owned_land
    )
    combined = _household_land_value_with_input(
        intensity,
        main,
        other_residential,
        non_residential,
        other_property,
        owned_land,
        main_land,
        covered,
    )
    # The main home's land is the only change, and it enters once.
    assert combined - engine == pytest.approx(
        np.where(covered, main_land - intensity * main, 0.0), abs=1e-4
    )
    other_part = intensity * (other_residential + non_residential + other_property)
    assert combined - other_part - owned_land == pytest.approx(
        np.where(covered, main_land, intensity * main), abs=1e-4
    )
    # An overlay that gave the regional intensity back would leave #2688's
    # land unchanged: nothing is dropped and nothing counted twice.
    assert _household_land_value_with_input(
        intensity,
        main,
        other_residential,
        non_residential,
        other_property,
        owned_land,
        intensity * main,
        covered,
    ) == pytest.approx(engine, rel=1e-12, abs=1e-6)
    # Land is never below owned land, and the main home's part never above its value.
    assert np.all(combined >= owned_land - 1e-6)
    assert np.all(np.where(covered, main_land, 0.0) <= main + 1e-6)


# ----------------------------------------------------------------------------
# The loader's rank bins and the committed resources


def _structure_payload(**changes) -> bytes:
    payload = {
        "kind": "uk_stock_cells_structure",
        "schema_version": 1,
        "columns": [
            "floor_area_mean",
            "retained_share_mean",
            "unit_cost_mean",
            "land_per_home_central",
        ],
        "rows": [[80.0, 0.6, 100_000.0, 200_000.0], [70.0, 0.5, 90_000.0, 150_000.0]],
        "social": {"columns": ["local_authority", "a", "b", "c", "d"], "rows": []},
        "level": {"kappa": 0.8, "status": "synthetic"},
        "value_block_sha256": "synthetic",
        "rank_bins": 2,
        "value_by_rank_bin": [[100.0, 200.0], [None, 300.0]],
        "unit_cost_by_rank_bin": [[10.0, 20.0], [None, 30.0]],
    }
    payload.update(changes)
    return json.dumps({k: v for k, v in payload.items() if v is not ...}).encode()


def test_the_loader_reads_the_rank_bins_and_refuses_misaligned_ones() -> None:
    structure = stock_cells.load_uk_stock_cells_structure(_structure_payload())
    assert structure.value_by_rank_bin.shape == (2, 2)
    assert np.isnan(structure.value_by_rank_bin[1, 0])
    assert np.isnan(structure.unit_cost_by_rank_bin[1, 0])
    absent = stock_cells.load_uk_stock_cells_structure(
        _structure_payload(
            value_by_rank_bin=..., unit_cost_by_rank_bin=..., rank_bins=...
        )
    )
    assert absent.value_by_rank_bin is None and absent.unit_cost_by_rank_bin is None
    for changes, match in (
        ({"unit_cost_by_rank_bin": ...}, "one rank-bin table"),
        ({"rank_bins": 3}, "do not align"),
        ({"value_by_rank_bin": [[100.0, 200.0]]}, "do not align"),
        ({"unit_cost_by_rank_bin": [[10.0, 20.0], [5.0, 30.0]]}, "without a cost"),
        ({"value_by_rank_bin": [[-1.0, 200.0], [None, 300.0]]}, "negative"),
    ):
        with pytest.raises(ValueError, match=match):
            stock_cells.load_uk_stock_cells_structure(_structure_payload(**changes))


@pytest.fixture(scope="module")
def committed():
    value = stock_cells.load_uk_stock_cells_value()
    structure = stock_cells.load_uk_stock_cells_structure(value=value)
    authorities = stock_cells.load_uk_la_land_shares()
    return value, structure, authorities


def _assert_authority_land(value, authorities, per_home, social_land, variant):
    """Each authority's land is its cells' private homes × ``per_home`` plus
    its social homes × ``social_land``, as the committed ``variant`` holds."""
    private = (
        pd.Series(value.private_count * per_home)
        .groupby(value.authority_of_rows())
        .sum()
    )
    social = {code: value.social[code][0] * social_land(code) for code in value.social}
    for i, code in enumerate(authorities.codes):
        assert private.get(code, 0.0) + social[code] == pytest.approx(
            authorities.land[variant][i], rel=1e-6, abs=2
        ), (variant, code)


def test_the_overlay_reads_the_committed_rank_bins_as_the_builder_did(
    committed,
) -> None:
    """Owners spread evenly over each cell's filled deciles carry the builder's
    land at the rank: by authority, the cells' private homes × the decile
    residuals' mean, plus the social homes at the central level, is the
    committed ``land_at_rank`` variant."""

    value, structure, authorities = committed
    shares = overlay.overlay_cells(value, structure)
    assert shares.rank_bins == structure.value_by_rank_bin.shape[1] == _BINS
    assert np.all((shares.land_share >= 0) & (shares.land_share <= 1))
    filled = np.isfinite(shares.land_share_by_rank_bin)
    assert np.array_equal(filled, np.isfinite(structure.value_by_rank_bin))
    assert np.all(shares.land_share_by_rank_bin[filled] <= 1)
    residual = np.where(
        filled, shares.land_share_by_rank_bin * structure.value_by_rank_bin, 0.0
    )
    per_home = residual.sum(axis=1) / np.maximum(filled.sum(axis=1), 1)
    _assert_authority_land(
        value,
        authorities,
        per_home,
        lambda code: structure.social[code][3],
        "land_at_rank",
    )
    assert authorities.kappa["land_at_rank"] == pytest.approx(shares.kappa)
    # The value block states each cell's pools, so the summary can count the
    # rows whose rank falls in two pools.
    for level in (value.means_level, value.knots_level):
        assert level is not None and level.shape == value.msoa.shape
        assert level.dtype == np.int64 and np.all(level >= 0)
    assert shares.rank_pool_differs is not None
    # The central share gives the cell's own land per home back.
    assert shares.land_share * value.mean_value == pytest.approx(
        structure.land_per_home, rel=1e-9, abs=0.02
    )


def test_the_overlay_at_tpas_own_costs_is_the_committed_kappa_1_variant(
    committed,
) -> None:
    value, structure, authorities = committed
    shares = overlay.overlay_cells(value, structure, kappa=1.0)
    _assert_authority_land(
        value,
        authorities,
        shares.land_per_home,
        lambda code: max(0.0, value.social[code][1] - structure.social[code][2]),
        "kappa_1",
    )
    assert set(shares.region_land_share) == set(value.msoa_region.values())
    assert all(0 <= share <= 1 for share in shares.region_land_share.values())
