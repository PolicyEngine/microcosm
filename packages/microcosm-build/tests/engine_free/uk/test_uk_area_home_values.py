"""The WAS chain's home values off each owner's (MSOA, council tax band) cell,
else its constituency, G8 (microcosm#931, microcosm#1521).

Invented households, toy knots, illustrative toy value blocks and a toy
regional reference only. The tests hold form F: an England and Wales owner's
value is its key's knots at a keyed point inside its weighted slice of its
rank group and geographic clone, divided by the region's regional uprating
factor on clone 0's draws, so the uprating, dividing by the kept draw, lands
it back on the knots; every other row keeps its draw bit for bit. Its key is
its cell for observed FRS bands and drawn SPI bands with owner homes, where
it ranks among the cell readers of the area draw's cell (its region, IMD
decile and band, as ``uk_draw_inputs`` gives them), else its constituency,
where it takes method v2's value bit for bit. They also hold the evidence to
rounded clone-0 source counts and the declaration to its reviewed form.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.country_spec import load_country_spec
from microcosm.build.source_manifest import (
    SourceOperationSpec,
    SourceStageSpec,
    _reject_executable_parameter_keys,
    _reject_incumbent_dependencies,
)
from microcosm.build.uk_runtime import area_home_values as ahv
from microcosm.build.uk_runtime.atomic_area_conditioning import (
    BAND_INPUT_COLUMN,
    DECILE_INPUT_COLUMN,
    IDENTITY_COLUMN,
    REGION_COLUMN,
    uk_draw_inputs,
)
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.build.uk_runtime.property_localisation import (
    RANK_BASIS_COLUMN,
    SLICE_POINT_COLUMN,
    localise_main_residence_values,
    owner_slice_uniforms,
)
from microcosm.build.uk_runtime.receipt_counts import (
    distinct_count,
    floored_share,
    rounded_count,
)
from microcosm.build.uk_runtime.regional_uprating import (
    UK_REGIONAL_LAND_VALUES_RESOURCE,
    regional_reference_factors,
    uprate_household_property_by_region,
)
from test_support.microcosm_build.uk_area_home_values import (
    TOY_UNUSED_MSOA,
    toy_area_home_values_resources,
    toy_knots_payload,
)

_GRID = [0.0, 0.5, 1.0]
_CAP = 1_200_000.0
#: Invented constituencies: two London seats, one North East seat, one Welsh
#: seat. The first London seat reads the cap from the median up.
_SEATS = {
    "E14000001": [200_000.0, _CAP, _CAP],
    "E14000002": [150_000.0, 300_000.0, 600_000.0],
    "E14000003": [100_000.0, 200_000.0, 400_000.0],
    "W07000001": [90_000.0, 180_000.0, 360_000.0],
}
_REGIONAL = {
    "values": [
        {"region": "LONDON", "avg_house_price": 500_000.0},
        {"region": "NORTH_EAST", "avg_house_price": 150_000.0},
        {"region": "WALES", "avg_house_price": 200_000.0},
        {"region": "SCOTLAND", "avg_house_price": 180_000.0},
    ]
}


def _knots_payload(seats=None) -> dict:
    return toy_knots_payload(seats or _SEATS, grid=_GRID, cap=_CAP)


def _resources(seats=None) -> ahv.UKAreaHomeValuesResources:
    return toy_area_home_values_resources(
        seats or _SEATS, _REGIONAL, grid=_GRID, cap=_CAP
    )


#: id, region, tenure, constituency, support channel, segment-2 draw, weight.
#: Each row's MSOA is its constituency's toy MSOA (:func:`_msoa_of`), its band
#: D, observed, and its IMD decile :data:`_DECILE`; the toy resources hold no
#: cell of those MSOAs unless a test gives them, so every owner reads its
#: constituency.
_ROWS = (
    (1, "LONDON", "OWNED_OUTRIGHT", "E14000001", "frs", 450_000.0, 2.0),
    (2, "LONDON", "OWNED_WITH_MORTGAGE", "E14000002", "frs", 300_000.0, 1.0),
    (3, "LONDON", "RENT_PRIVATELY", "E14000001", "frs", 0.0, 1.0),
    # An SPI copy: it ranks beside the FRS owners but is left out of the mean.
    (4, "LONDON", "OWNED_OUTRIGHT", "E14000002", "spi", 900_000.0, 0.5),
    (5, "NORTH_EAST", "OWNED_OUTRIGHT", "E14000003", "frs", 120_000.0, 3.0),
    (6, "NORTH_EAST", "OWNED_WITH_MORTGAGE", "E14000003", "frs", 160_000.0, 1.0),
    (7, "WALES", "OWNED_OUTRIGHT", "W07000001", "frs", 200_000.0, 2.0),
    # An owner the chain gave no main residence.
    (8, "WALES", "OWNED_OUTRIGHT", "W07000001", "frs", 0.0, 1.0),
    (9, "SCOTLAND", "OWNED_OUTRIGHT", "S14000001", "frs", 250_000.0, 2.0),
    (10, "NORTHERN_IRELAND", "OWNED_OUTRIGHT", "N05000001", "frs", 150_000.0, 1.0),
    (11, "SCOTLAND", "RENT_FROM_COUNCIL", "S14000001", "frs", 0.0, 1.0),
)
_ENGLAND_WALES_OWNERS = (1, 2, 4, 5, 6, 7)
#: The invented rows' IMD decile, unless a test gives them others.
_DECILE = 4


def _msoa_of(constituency: str) -> object:
    """A toy MSOA in a toy constituency's nation: ``E14000002`` holds
    ``E02000002``; Northern Ireland has no MSOA."""

    code = str(constituency)
    return pd.NA if code.startswith("N") else f"{code[0]}02{code[3:]}"


def _household(
    rows=_ROWS, *, band=None, observed=None, decile=None
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    household = pd.DataFrame(
        {
            "household_id": np.array([row[0] for row in rows], dtype=np.int64),
            "region": [row[1] for row in rows],
            "tenure_type": [row[2] for row in rows],
            "constituency_code": pd.array([row[3] for row in rows], dtype="string"),
            "msoa_code": pd.array([_msoa_of(row[3]) for row in rows], dtype="string"),
            "council_tax_band": ["D"] * len(rows) if band is None else list(band),
            "council_tax_band_observed": (
                np.ones(len(rows), dtype=bool)
                if observed is None
                else np.asarray(observed, dtype=bool)
            ),
            "imd_decile": (
                np.full(len(rows), _DECILE, dtype=np.int64)
                if decile is None
                else np.asarray(decile, dtype=np.int64)
            ),
            "household_support_channel": [row[4] for row in rows],
            "source_household_id": np.array([row[0] for row in rows], dtype=np.int64),
        }
    )
    drawn = np.array([row[5] for row in rows], dtype=float)
    weights = np.array([row[6] for row in rows], dtype=float)
    return household, drawn, weights


def _expected(household, drawn, weights, resources) -> tuple[np.ndarray, np.ndarray]:
    """Form F from the public helpers, as method v2 took it off the
    constituencies: the knot value at the rank, then divided by the region's
    factor on the draw. Every owner reads its constituency where no owner's
    cell is readable, as with the toy resources' default block."""

    clone = (
        household["household_clone_index"].to_numpy(dtype=np.int64)
        if "household_clone_index" in household.columns
        else np.zeros(len(household), dtype=np.int64)
    )
    rank, _ = owner_slice_uniforms(
        key=household["household_id"].astype(str).to_numpy(dtype=object),
        cell=household["constituency_code"].astype(object).to_numpy(dtype=object),
        stratum=clone,
        tenure_type=household["tenure_type"].to_numpy(),
        value=drawn,
        weight=weights,
        stream=ahv.AREA_HOME_VALUES_STREAM,
    )
    knot, rewritten = localise_main_residence_values(
        u=rank,
        constituency_code=household["constituency_code"].to_numpy(dtype=object),
        tenure_type=household["tenure_type"].to_numpy(),
        value=drawn,
        knots=resources.knots,
    )
    columns = [
        column
        for column in ("region", "household_support_channel", "household_clone_index")
        if column in household.columns
    ]
    factors = regional_reference_factors(
        household.loc[:, columns].assign(main_residence_value=drawn), _REGIONAL
    )
    expected = knot.copy()
    for region, factor in factors.items():
        rows = rewritten & (household["region"].to_numpy() == region)
        expected[rows] = knot[rows] / factor
    return expected, knot


def _bits(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).view(np.int64)


def _no_data_digit(message: str) -> bool:
    """No digit beyond the issue reference, the design item and the
    declaration's key names."""

    stripped = re.sub(r"microcosm#\d+|C-\d+|sha256", "", message)
    return re.search(r"\d", stripped) is None


# --- The values ------------------------------------------------------------------


def test_england_and_wales_owners_read_their_seat_divided_by_the_factor() -> None:
    household, drawn, weights = _household()
    resources = _resources()

    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )

    expected, knot = _expected(household, drawn, weights, resources)
    assert _bits(result.value).tolist() == _bits(expected).tolist()
    ids = household["household_id"].to_numpy()
    assert sorted(ids[result.rewritten].tolist()) == list(_ENGLAND_WALES_OWNERS)
    # By hand for the North East: two owners of one seat at weights 3 and 1
    # hold the slices [0, 0.75) and [0.75, 1) of its weight, so they read
    # between 100,000 and 300,000 and between 300,000 and 400,000 off its
    # knots, and the region's factor on the draw is 150,000 over their mean
    # of 140,000.
    north_east = household["region"].to_numpy() == "NORTH_EAST"
    low, high = knot[north_east].tolist()
    assert 100_000.0 <= low < 300_000.0 <= high < 400_000.0
    assert result.value[north_east].tolist() == pytest.approx(
        [low * 140_000.0 / 150_000.0, high * 140_000.0 / 150_000.0]
    )
    # Scotland, Northern Ireland, renters and the owner without a positive
    # draw keep the draw bit for bit; the draw is the rank basis on every row.
    kept = ~result.rewritten
    assert _bits(result.value[kept]).tolist() == _bits(drawn[kept]).tolist()
    assert _bits(result.rank_basis).tolist() == _bits(drawn).tolist()


def test_the_regional_uprating_lands_localised_homes_on_the_knots() -> None:
    """Declaring the kept draw its denominator, the uprating computes each
    region's factor from the same rows and values, bit for bit, so England
    and Wales main residences return to their knot value to one rounding
    (form F, C-15)."""

    household, drawn, weights = _household()
    resources = _resources()
    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )
    _, knot = _expected(household, drawn, weights, resources)
    uprating_input = household.assign(
        main_residence_value=result.value,
        property_wealth=result.value + 1_000.0,
        **{RANK_BASIS_COLUMN: result.rank_basis},
    )

    on_draw = regional_reference_factors(
        household.loc[:, ["region", "household_support_channel"]].assign(
            main_residence_value=drawn
        ),
        _REGIONAL,
    )
    on_basis = regional_reference_factors(
        uprating_input, _REGIONAL, denominator_column=RANK_BASIS_COLUMN
    )
    assert list(on_basis) == list(on_draw)
    assert (
        _bits(list(on_basis.values())).tolist()
        == _bits(list(on_draw.values())).tolist()
    )
    uprated = uprate_household_property_by_region(
        uprating_input, _REGIONAL, denominator_column=RANK_BASIS_COLUMN
    )
    rewritten = result.rewritten
    landed = uprated["main_residence_value"].to_numpy()[rewritten]
    assert np.all(np.abs(landed - knot[rewritten]) <= np.spacing(knot[rewritten]))
    # Scotland is uprated by the factor on its draw, as before.
    scotland = (household["region"] == "SCOTLAND").to_numpy() & (drawn > 0)
    assert uprated["main_residence_value"].to_numpy()[scotland].tolist() == (
        pytest.approx((drawn[scotland] * on_draw["SCOTLAND"]).tolist())
    )


def test_geographic_clone_zero_takes_the_one_clone_values() -> None:
    """Ranked within its constituency and clone, with the factor's mean over
    clone 0's rows, geographic clone 0 of K clones takes the one-clone frame's
    values, to rounding, whatever the other clones draw and wherever they sit
    (microcosm#931)."""

    household, drawn, weights = _household()
    resources = _resources()
    one = ahv.localise_area_home_values(household, weights, drawn, resources=resources)
    k = 3
    rng = np.random.default_rng(7)
    tables, draws = [], []
    for clone in range(k):
        table = household.assign(
            household_clone_index=np.full(len(household), clone, dtype=np.int64)
        )
        draw = drawn
        if clone:
            table = table.assign(household_id=table["household_id"] + 100 * clone)
            london = (table["region"] == "LONDON").to_numpy()
            swapped = table["constituency_code"].map(
                {"E14000001": "E14000002", "E14000002": "E14000001"}
            )
            table.loc[london, "constituency_code"] = swapped[london]
            table["msoa_code"] = pd.array(
                [_msoa_of(code) for code in table["constituency_code"]],
                dtype="string",
            )
            draw = np.where(drawn > 0, drawn * rng.uniform(0.5, 1.5, len(drawn)), 0.0)
        tables.append(table)
        draws.append(draw)
    many_household = pd.concat(tables, ignore_index=True)
    many = ahv.localise_area_home_values(
        many_household,
        np.tile(weights / k, k),
        np.concatenate(draws),
        resources=resources,
    )
    zero = many_household["household_clone_index"].to_numpy() == 0
    np.testing.assert_allclose(many.value[zero], one.value, rtol=1e-12, atol=0)
    assert many.rewritten[zero].tolist() == one.rewritten.tolist()


def test_a_home_at_the_knots_cap_comes_back_at_most_at_the_cap() -> None:
    """The uprating multiplies a localised home back by its region's factor,
    so a home at the knots' cap, divided and multiplied by a factor whose
    round trip rounds up, would land one rounding above the cap: past
    uk_support's price-paid bound, which is the cap, and the support check's
    slack. The localiser takes the largest quotient whose product is the cap
    or below (microcosm#931). Invented owners, a toy seat that reaches the
    committed bound's cap from the median up, and an invented London price
    chosen so the plain quotient would round up."""

    from importlib.resources import files

    from microcosm.build.gates import support_gate

    bounds = json.loads(
        files("microcosm.build.uk")
        .joinpath("price_paid_property_support_bounds.json")
        .read_text(encoding="utf-8")
    )["bounds"]
    cap = float(bounds["main_residence_value"][1])
    household = pd.DataFrame(
        {
            "household_id": np.arange(1, 5, dtype=np.int64),
            "region": ["LONDON"] * 4,
            "tenure_type": ["OWNED_OUTRIGHT"] * 4,
            "constituency_code": pd.array(["E14000001"] * 4, dtype="string"),
            "msoa_code": pd.array(["E02000001"] * 4, dtype="string"),
            "council_tax_band": ["D"] * 4,
            "council_tax_band_observed": np.ones(4, dtype=bool),
            "imd_decile": np.full(4, _DECILE, dtype=np.int64),
            "source_household_id": np.arange(1, 5, dtype=np.int64),
        }
    )
    drawn = np.array([300_000.0, 400_000.0, 500_000.0, 900_000.0])
    weights = np.ones(4)
    mean = float(np.sort(drawn).sum() / len(drawn))
    rounding_up = [
        float(price)
        for price in np.linspace(600_000.0, 700_000.0, 2_001)
        if (cap / (price / mean)) * (price / mean) > cap
    ]
    assert rounding_up, "no invented price rounds the cap's round trip up"
    regional = {"values": [{"region": "LONDON", "avg_house_price": rounding_up[0]}]}
    resources = toy_area_home_values_resources(
        {"E14000001": [100_000.0, cap, cap]}, regional, grid=_GRID, cap=cap
    )

    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )
    uprated = uprate_household_property_by_region(
        household.assign(
            main_residence_value=result.value,
            property_wealth=result.value,
            **{RANK_BASIS_COLUMN: result.rank_basis},
        ),
        regional,
        denominator_column=RANK_BASIS_COLUMN,
    )
    landed = uprated["main_residence_value"].to_numpy()
    # The two owners ranked from the median up read the cap; the uprating
    # returns them to it or a few roundings below, never above.
    at_cap = np.array([False, False, True, True])
    assert result.sources_at_cap == 2
    assert np.all(landed[at_cap] <= cap)
    assert np.all(landed[at_cap] >= cap - 4 * np.spacing(cap))
    assert support_gate(
        {"main_residence_value": landed},
        {"main_residence_value": tuple(bounds["main_residence_value"])},
    ).passed


def _random_households(n: int = 240, seed: int = 931):
    """Invented owners and renters over the toy seats, in two clones and two
    channels, with non-integer draws and weights, so that a sum taken in row
    order would differ in its last bits; every fifth London owner ties on its
    draw with the one before it."""

    rng = np.random.default_rng(seed)
    seats = {
        "LONDON": ["E14000001", "E14000002"],
        "NORTH_EAST": ["E14000003"],
        "WALES": ["W07000001"],
        "SCOTLAND": ["S14000001"],
        "NORTHERN_IRELAND": ["N05000001"],
    }
    regions = rng.choice(list(seats), n)
    clone = (np.arange(n) % 2).astype(np.int64)
    household = pd.DataFrame(
        {
            "household_id": np.arange(1, n + 1, dtype=np.int64) + clone * 10**9,
            "region": regions,
            "tenure_type": rng.choice(
                ["OWNED_OUTRIGHT", "OWNED_WITH_MORTGAGE", "RENT_PRIVATELY"],
                n,
                p=[0.4, 0.3, 0.3],
            ),
            "constituency_code": pd.array(
                [rng.choice(seats[region]) for region in regions], dtype="string"
            ),
            "household_support_channel": rng.choice(["frs", "spi"], n, p=[0.85, 0.15]),
            "council_tax_band": rng.choice(["B", "D", "F"], n),
            "council_tax_band_observed": rng.uniform(size=n) > 0.2,
            # Every code the root writes, 0 (none observed) included, set
            # without a draw so the generator's later draws stay as they were.
            "imd_decile": (np.arange(n, dtype=np.int64) * 7) % 11,
            "source_household_id": np.arange(1, n + 1, dtype=np.int64) // 2,
            "household_clone_index": clone,
        }
    )
    household.insert(
        4,
        "msoa_code",
        pd.array(
            [_msoa_of(code) for code in household["constituency_code"]],
            dtype="string",
        ),
    )
    owner = household["tenure_type"].str.startswith("OWNED").to_numpy()
    drawn = np.where(
        owner & (rng.uniform(size=n) > 0.1), rng.lognormal(12.3, 0.6, n), 0.0
    )
    london = np.flatnonzero(owner & (drawn > 0) & (regions == "LONDON"))
    drawn[london[1::5]] = drawn[london[0::5][: len(london[1::5])]]
    return household, drawn, rng.uniform(0.2, 3.0, n)


def test_a_row_reads_its_value_whatever_the_table_order() -> None:
    household, drawn, weights = _random_households()
    resources = _resources()
    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )
    assert result.rewritten.any() and not result.rewritten.all()
    rng = np.random.default_rng(1112)
    for _ in range(5):
        order = rng.permutation(len(household))
        shuffled = ahv.localise_area_home_values(
            household.iloc[order].reset_index(drop=True),
            weights[order],
            drawn[order],
            resources=resources,
        )

        assert _bits(shuffled.value).tolist() == _bits(result.value[order]).tolist()
        assert shuffled.rewritten.tolist() == result.rewritten[order].tolist()
        assert shuffled.evidence() == result.evidence()


def test_ties_break_on_the_declared_stream() -> None:
    """Twelve London owners tie on their draw in one seat whose knots rise
    strictly: their order, and so their values, is the declared stream's."""

    rows = tuple(
        (100 + index, "LONDON", "OWNED_OUTRIGHT", "E14000002", "frs", 333_000.0, 1.0)
        for index in range(12)
    )
    household, drawn, weights = _household(rows)
    resources = _resources()

    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )

    expected, _ = _expected(household, drawn, weights, resources)
    assert _bits(result.value).tolist() == _bits(expected).tolist()
    assert len(set(result.value.tolist())) == 12


def test_a_copy_sharing_its_parents_source_ranks_on_its_own_key() -> None:
    """Real support copies keep their FRS parent's true source: the rank still
    keys each row on its own household id, and the evidence counts the copy
    and its parent once."""

    household, drawn, weights = _household()
    # Row 4 is the SPI support copy; here it keeps household 1's source.
    household.loc[household["household_id"] == 4, "source_household_id"] = 1
    resources = _resources()

    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )

    expected, _ = _expected(household, drawn, weights, resources)
    assert _bits(result.value).tolist() == _bits(expected).tolist()
    # London's rewritten rows rest on two true sources, not three.
    assert result.evidence()["sources_rewritten_by_region"]["E12000007"] == "<3"


def test_the_rank_is_its_own_stream_with_no_seed_of_its_own() -> None:
    """Seed source NONE with a fixed keyed stream, as ruled for the retired
    regional_home_values on 9 Nov (C-43); the stream is the step's own, not
    that stage's ``uk-spine-regional-home-values-v1``."""

    assert ahv.AREA_HOME_VALUES_STREAM == (
        "sha256-u53-v1",
        "uk-spine-area-home-values-v1",
        0,
        0,
    )
    parameters = ahv.area_home_values_operation_parameters()
    assert parameters["stream"] == list(ahv.AREA_HOME_VALUES_STREAM)
    assert "seed" not in parameters


# --- The evidence ------------------------------------------------------------------


def test_the_evidence_counts_rounded_sources_and_carries_no_value() -> None:
    household, drawn, weights = _household()
    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=_resources()
    )

    evidence = result.evidence()
    assert evidence == {
        "clone_count": 1,
        "counted_among": "clone_0",
        # Three London sources, two in the North East and one in Wales, as
        # receipt_counts rounds them.
        "sources_rewritten_by_region": {
            "E12000001": "<3",
            "E12000007": "3-9",
            "W92000004": "<3",
        },
        # No toy owner's cell is in the default block: all six sources fall
        # back to their constituency for a missing cell.
        "sources_by_home_value_source": {
            "msoa_band_cell": 0,
            "constituency_band_not_observed": 0,
            "constituency_cell_missing": "3-9",
            "constituency_cell_without_owner_homes": 0,
        },
        # The first London owner reads its seat's cap.
        "sources_at_cap": "<3",
        "knots_basis_year": 2024,
        "cells_level": "msoa_council_tax_band",
        "cells_sha256": _resources().cells_sha256,
        "knots_sha256": _resources().knots_sha256,
        "knots_level": "constituency",
        "regional_reference_sha256": _resources().regional_reference_sha256,
        "ranking": {
            "rank_basis": "weighted_slice_within_region_imd_decile_band_and_clone",
            "fallback_rank_basis": "weighted_slice_within_constituency_and_clone",
        },
        # No owner reads a cell, so the cell rank ranks no one.
        "cell_rank": {
            "groups": 0,
            "ranked_sources": 0,
            "sources_alone_in_group": 0,
            "share_alone_in_group": 0,
        },
        "rank_basis_column": RANK_BASIS_COLUMN,
        "slice_point_column": SLICE_POINT_COLUMN,
        "stream": list(ahv.AREA_HOME_VALUES_STREAM),
        "method": ahv.METHOD_VERSION,
    }
    printed = repr(result)
    assert "450000" not in printed and "rank_basis=array" not in printed
    assert "slice_point=array" not in printed


def _cloned(k: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    household, drawn, weights = _household()
    tables = []
    for clone in range(k):
        table = household.copy()
        table["household_id"] = household["household_id"] + clone * 10**9
        table["household_clone_index"] = np.int64(clone)
        tables.append(table)
    return (
        pd.concat(tables, ignore_index=True),
        np.tile(drawn, k),
        np.tile(weights / k, k),
    )


@pytest.mark.parametrize("k", [2, 3])
def test_the_evidence_counts_clone_zero_and_is_the_same_at_every_k(k) -> None:
    """The regions' rewritten sources do not grow with K. The sources at the
    cap are clone 0's own: the clones of one household tie on their draw, so
    which of them a tie-break ranks higher is the stream's, and clone 0's
    count is recounted here from its own rows."""

    from microcosm.build.uk_runtime.receipt_counts import (
        distinct_count,
        support_band,
    )

    household, drawn, weights = _household()
    resources = _resources()
    single = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )
    cloned_household, cloned_drawn, cloned_weights = _cloned(k)
    cloned = ahv.localise_area_home_values(
        cloned_household, cloned_weights, cloned_drawn, resources=resources
    )

    single_evidence = single.evidence()
    cloned_evidence = cloned.evidence()
    assert cloned_evidence["clone_count"] == k
    assert (
        cloned_evidence["sources_rewritten_by_region"]
        == single_evidence["sources_rewritten_by_region"]
    )
    assert {
        key: value
        for key, value in cloned_evidence.items()
        if key not in {"clone_count", "sources_at_cap"}
    } == {
        key: value
        for key, value in single_evidence.items()
        if key not in {"clone_count", "sources_at_cap"}
    }
    _, knot = _expected(cloned_household, cloned_drawn, cloned_weights, resources)
    clone_zero = cloned_household["household_clone_index"].to_numpy() == 0
    assert cloned_evidence["sources_at_cap"] == support_band(
        distinct_count(
            cloned_household["source_household_id"].to_numpy(),
            cloned.rewritten & clone_zero & (knot >= _CAP),
            cloned_weights,
        )
    )
    # Every clone of an England and Wales owner is rewritten; the others keep
    # their draw.
    assert int(cloned.rewritten.sum()) == k * int(single.rewritten.sum())


def _area_rows() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """London owners on one seat, ids minted through the copy-id table. Clone
    0: households 1 and 2, an SPI copy of household 1 (its true source 1)
    and household 3, which drew no home. Clone 1: the same rows, with
    household 3 drawn."""

    from microcosm.build.uk_runtime import copy_id_table

    base = (
        (1, 1, "frs", 450_000.0),
        (2, 2, "frs", 300_000.0),
        (1 + copy_id_table.radix("spi_support_channel"), 1, "spi", 400_000.0),
        (3, 3, "frs", 0.0),
    )
    rows = [(*row, 0) for row in base]
    for row_id, source, channel, value in base:
        clone_id = int(
            copy_id_table.mint(np.array([row_id]), "geographic_support", 1)[0]
        )
        rows.append((clone_id, source, channel, 350_000.0 if source == 3 else value, 1))
    household = pd.DataFrame(
        {
            "household_id": np.array([row[0] for row in rows], dtype=np.int64),
            "region": ["LONDON"] * len(rows),
            "tenure_type": ["OWNED_OUTRIGHT"] * len(rows),
            "constituency_code": pd.array(["E14000002"] * len(rows), dtype="string"),
            "msoa_code": pd.array(["E02000002"] * len(rows), dtype="string"),
            "council_tax_band": ["D"] * len(rows),
            "council_tax_band_observed": np.ones(len(rows), dtype=bool),
            "imd_decile": np.full(len(rows), _DECILE, dtype=np.int64),
            "household_support_channel": [row[2] for row in rows],
            "source_household_id": np.array([row[1] for row in rows], dtype=np.int64),
            "household_clone_index": np.array([row[4] for row in rows], dtype=np.int64),
        }
    )
    drawn = np.array([row[3] for row in rows], dtype=float)
    return household, drawn, np.ones(len(rows), dtype=float)


def test_the_evidence_counts_distinct_sources_in_clone_zero() -> None:
    """Clone 0 rewrites households 1 and 2 and the copy of household 1: two
    true sources ("<3"). Counted over rows that is three, and over every
    clone household 3 joins: either reads "3-9" (C-44)."""

    household, drawn, weights = _area_rows()

    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=_resources()
    )

    assert result.evidence()["sources_rewritten_by_region"] == {"E12000007": "<3"}


def test_the_evidence_counts_the_sources_at_the_cap_in_clone_zero() -> None:
    """Every rewritten row reads the cap on this seat: clone 0 holds two true
    sources there ("<3"); clone 0's rows are three and every clone's sources
    three ("3-9")."""

    household, drawn, weights = _area_rows()
    household["constituency_code"] = pd.array(
        ["E14000009"] * len(household), dtype="string"
    )
    seats = {**_SEATS, "E14000009": [_CAP, _CAP, _CAP]}

    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=_resources(seats)
    )

    assert result.evidence()["sources_at_cap"] == "<3"


def test_a_row_of_zero_weight_carries_no_source_into_the_evidence() -> None:
    """A rewritten clone-0 row of zero weight carries no localised value into
    a weighted figure, so its source does not count (receipt_counts'
    carrier rule, microcosm#1262)."""

    household, drawn, weights = _area_rows()
    single = ahv.localise_area_home_values(
        household, weights, drawn, resources=_resources()
    )
    extra = pd.DataFrame(
        {
            "household_id": np.array([4], dtype=np.int64),
            "region": ["LONDON"],
            "tenure_type": ["OWNED_OUTRIGHT"],
            "constituency_code": pd.array(["E14000002"], dtype="string"),
            "msoa_code": pd.array(["E02000002"], dtype="string"),
            "council_tax_band": ["D"],
            "council_tax_band_observed": np.array([True]),
            "imd_decile": np.array([_DECILE], dtype=np.int64),
            "household_support_channel": ["frs"],
            "source_household_id": np.array([4], dtype=np.int64),
            "household_clone_index": np.array([0], dtype=np.int64),
        }
    )
    with_zero = pd.concat([household, extra], ignore_index=True)

    # The lowest draw in its seat: a zero-weight owner holds an empty slice
    # where its draw ranks, here the bottom of its seat's knots.
    result = ahv.localise_area_home_values(
        with_zero,
        np.append(weights, 0.0),
        np.append(drawn, 250_000.0),
        resources=_resources(),
    )

    assert result.rewritten[-1]
    assert (
        result.evidence()["sources_rewritten_by_region"]
        == single.evidence()["sources_rewritten_by_region"]
        == {"E12000007": "<3"}
    )


# --- The refusals -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("row", "constituency"),
    [
        # An England owner placed in a Scottish constituency.
        (0, "S14000001"),
        # A Scottish owner placed in an English one.
        (8, "E14000001"),
        # An England owner with no constituency.
        (4, pd.NA),
    ],
)
def test_an_owner_outside_its_regions_nation_is_refused(row, constituency) -> None:
    household, drawn, weights = _household()
    household.loc[row, "constituency_code"] = constituency

    with pytest.raises(ValueError, match="in its FRS region's nation") as caught:
        ahv.localise_area_home_values(household, weights, drawn, resources=_resources())
    assert _no_data_digit(str(caught.value))


def test_a_seat_without_knots_and_a_knot_at_zero_are_refused() -> None:
    household, drawn, weights = _household()
    seats = {code: knots for code, knots in _SEATS.items() if code != "W07000001"}
    with pytest.raises(ValueError, match="No value knots") as caught:
        ahv.localise_area_home_values(
            household, weights, drawn, resources=_resources(seats)
        )
    assert _no_data_digit(str(caught.value))
    # A seat whose knots are zero throughout: wherever an owner's slice point
    # falls, it reads zero.
    zero = {**_SEATS, "E14000003": [0.0, 0.0, 0.0]}
    with pytest.raises(ValueError, match="not positive") as caught:
        ahv.localise_area_home_values(
            household, weights, drawn, resources=_resources(zero)
        )
    assert _no_data_digit(str(caught.value))


def test_missing_and_misaligned_inputs_are_refused_by_name() -> None:
    household, drawn, weights = _household()
    with pytest.raises(ValueError, match="constituency_code") as caught:
        ahv.localise_area_home_values(
            household.drop(columns=["constituency_code"]),
            weights,
            drawn,
            resources=_resources(),
        )
    assert _no_data_digit(str(caught.value))
    with pytest.raises(ValueError, match="source_household_id"):
        ahv.localise_area_home_values(
            household.drop(columns=["source_household_id"]),
            weights,
            drawn,
            resources=_resources(),
        )
    with pytest.raises(ValueError, match="one drawn value and one weight"):
        ahv.localise_area_home_values(
            household, weights[:-1], drawn, resources=_resources()
        )
    with pytest.raises(ValueError, match="finite"):
        ahv.localise_area_home_values(
            household, weights, np.where(drawn > 0, np.inf, 0.0), resources=_resources()
        )
    with pytest.raises(ValueError, match="imd_decile") as caught:
        ahv.localise_area_home_values(
            household.drop(columns=["imd_decile"]),
            weights,
            drawn,
            resources=_resources(),
        )
    assert _no_data_digit(str(caught.value))
    # The decile as the root writes it, or refused: a float column, a missing
    # code and a code no decile is.
    for decile in (
        household["imd_decile"].astype(float),
        pd.array([pd.NA, *household["imd_decile"].iloc[1:]], dtype="Int64"),
        household["imd_decile"].where(household["household_id"] != 2, 11),
    ):
        with pytest.raises(ValueError, match="imd_decile") as caught:
            ahv.localise_area_home_values(
                household.assign(imd_decile=decile),
                weights,
                drawn,
                resources=_resources(),
            )
        assert _no_data_digit(str(caught.value))


# --- The localiser on a frame --------------------------------------------------------


def _frame(household: pd.DataFrame, weights: np.ndarray):
    person = pd.DataFrame(
        {
            "person_id": household["household_id"].to_numpy() * 10,
            "person_benunit_id": household["household_id"].to_numpy() * 10,
            "person_household_id": household["household_id"].to_numpy(),
        }
    )
    benunit = pd.DataFrame({"benunit_id": household["household_id"].to_numpy() * 10})
    return uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        time_period="2023",
        household_weights=weights,
    )


def test_the_localiser_reads_the_stages_frame_and_its_weights() -> None:
    household, drawn, weights = _household()
    resources = _resources()
    localiser = ahv.UKAreaHomeValuesLocaliser.from_frame(
        _frame(household, weights), resources=resources
    )

    result = localiser(drawn)
    direct = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )
    assert _bits(result.value).tolist() == _bits(direct.value).tolist()
    assert result.evidence() == direct.evidence()
    with pytest.raises(ValueError, match="constituency_code"):
        ahv.UKAreaHomeValuesLocaliser.from_frame(
            _frame(household.drop(columns=["constituency_code"]), weights),
            resources=resources,
        )


def test_the_committed_resources_load_with_their_digests() -> None:
    resources = ahv.load_committed_area_home_values_resources()

    assert resources.knots.quantiles
    assert all(code[0] in "EW" for code in resources.knots.quantiles)
    assert isinstance(resources.regional_reference["values"], list)
    for digest in (
        resources.knots_sha256,
        resources.regional_reference_sha256,
        resources.cells_sha256,
    ):
        assert re.fullmatch(r"[0-9a-f]{64}", digest)
    # The value block: England and Wales MSOAs by band, on the knots' price
    # basis, read by the key the step builds.
    cells = resources.cells
    assert cells.basis_year == resources.knots.basis_year == 2024
    assert all(key[:3] in ("E02", "W02") for key in cells.keys[:50])
    assert cells.keys.is_unique
    assert len(cells.owner_homes) == len(cells.keys)
    # The knots' regions for the FRS regions are England's nine and Wales.
    assert sorted(ahv.FRS_REGION_TO_KNOTS_REGION.values()) == [
        *(f"E1200000{index}" for index in range(1, 10)),
        "W92000004",
    ]


# --- The declaration -----------------------------------------------------------------


def _was_stage(
    *,
    localise: bool = True,
    exempt: tuple[str, ...] | None = None,
    outputs: tuple[str, ...] | None = None,
    artifacts: tuple[dict, ...] | None = None,
    parameters: dict | None = None,
) -> SourceStageSpec:
    """A WAS stage carrying what the area home values need to be declared."""

    operations = [
        SourceOperationSpec(
            kind="support_clip",
            parameters={
                "range": "donor_realized",
                **(
                    {"exempt": list(exempt)}
                    if exempt is not None
                    else (
                        {"exempt": list(ahv.AREA_HOME_VALUES_EXEMPT_COLUMNS)}
                        if localise
                        else {}
                    )
                ),
            },
        )
    ]
    if localise:
        operations.append(
            SourceOperationSpec(
                kind=ahv.AREA_HOME_VALUES_OPERATION_KIND,
                parameters=parameters or ahv.area_home_values_operation_parameters(),
            )
        )
    declared_artifacts = (
        artifacts
        if artifacts is not None
        else tuple(
            {
                "role": role,
                "kind": "public_aggregate_reference",
                "resource": resource,
                "format": "json",
                "runtime_sha256_required": True,
            }
            for role, resource in (
                (ahv.CELLS_ARTIFACT_ROLE, ahv.CELLS_RESOURCE),
                (ahv.KNOTS_ARTIFACT_ROLE, ahv.KNOTS_RESOURCE),
                (
                    ahv.REGIONAL_REFERENCE_ARTIFACT_ROLE,
                    UK_REGIONAL_LAND_VALUES_RESOURCE,
                ),
            )
        )
        if localise
        else ()
    )
    return SourceStageSpec(
        stage="was_wealth",
        survey="test",
        source="test",
        grain="household",
        artifacts=declared_artifacts,
        operations=tuple(operations),
        outputs=outputs
        if outputs is not None
        else (
            ("main_residence_value", RANK_BASIS_COLUMN, SLICE_POINT_COLUMN)
            if localise
            else ()
        ),
    )


def test_the_reviewed_operation_is_declarative() -> None:
    parameters = ahv.area_home_values_operation_parameters()
    _reject_executable_parameter_keys(
        parameters, context=ahv.AREA_HOME_VALUES_OPERATION_KIND
    )
    _reject_incumbent_dependencies(
        parameters, context=ahv.AREA_HOME_VALUES_OPERATION_KIND
    )
    assert json.loads(json.dumps(parameters)) == parameters
    assert parameters["cells"] == ahv.CELLS_RESOURCE == "stock_cells_value.json"
    assert parameters["cells_level"] == "msoa_council_tax_band"
    assert (
        parameters["msoa_column"],
        parameters["band_column"],
        parameters["band_observed_column"],
        parameters["decile_column"],
    ) == ("msoa_code", "council_tax_band", "council_tax_band_observed", "imd_decile")
    assert parameters["knots"] == ahv.KNOTS_RESOURCE
    assert parameters["regional_reference"] == UK_REGIONAL_LAND_VALUES_RESOURCE
    assert parameters["knots_level"] == "constituency"
    assert parameters["method"] == "uk-spine-area-home-values-v3"
    assert parameters["rank_basis_column"] == RANK_BASIS_COLUMN
    assert parameters["slice_point_column"] == SLICE_POINT_COLUMN
    assert parameters["region_map"] == dict(
        sorted(ahv.FRS_REGION_TO_KNOTS_REGION.items())
    )


def test_a_stage_declares_the_step_whole_or_not_at_all() -> None:
    assert ahv.area_home_values_declared(_was_stage()) is True
    assert ahv.area_home_values_declared(_was_stage(localise=False)) is False
    assert ahv.support_clip_exemptions(_was_stage()) == frozenset(
        ahv.AREA_HOME_VALUES_EXEMPT_COLUMNS
    )
    assert ahv.support_clip_exemptions(_was_stage(localise=False)) == frozenset()
    # The packaged WAS stage declares it whole (microcosm#931).
    packaged = load_country_spec("uk").sources.stage_map()["was_wealth"]
    assert ahv.area_home_values_declared(packaged) is True
    assert ahv.support_clip_exemptions(packaged) == frozenset(
        ahv.AREA_HOME_VALUES_EXEMPT_COLUMNS
    )
    (operation,) = [
        operation
        for operation in packaged.operations
        if operation.kind == ahv.AREA_HOME_VALUES_OPERATION_KIND
    ]
    assert dict(operation.parameters) == ahv.area_home_values_operation_parameters()


@pytest.mark.parametrize(
    ("stage", "fragment"),
    [
        (
            lambda: _was_stage(localise=False, exempt=("main_residence_value",)),
            "without",
        ),
        (
            lambda: _was_stage(localise=False, outputs=(RANK_BASIS_COLUMN,)),
            "without",
        ),
        (
            lambda: _was_stage(localise=False, outputs=(SLICE_POINT_COLUMN,)),
            "without",
        ),
        (lambda: _was_stage(exempt=()), "exempt exactly"),
        (lambda: _was_stage(exempt=("main_residence_value",)), "exempt exactly"),
        (lambda: _was_stage(outputs=("main_residence_value",)), "among its outputs"),
        # The draw without the point a moved copy reads its home at.
        (
            lambda: _was_stage(outputs=("main_residence_value", RANK_BASIS_COLUMN)),
            "among its outputs",
        ),
        (lambda: _was_stage(artifacts=()), "artifacts"),
        (
            lambda: _was_stage(
                artifacts=(
                    {
                        "role": ahv.CELLS_ARTIFACT_ROLE,
                        "resource": ahv.CELLS_RESOURCE,
                        "runtime_sha256_required": True,
                    },
                    {
                        "role": ahv.KNOTS_ARTIFACT_ROLE,
                        "resource": ahv.KNOTS_RESOURCE,
                        "runtime_sha256_required": True,
                    },
                    {
                        "role": ahv.REGIONAL_REFERENCE_ARTIFACT_ROLE,
                        "resource": UK_REGIONAL_LAND_VALUES_RESOURCE,
                    },
                )
            ),
            "artifacts",
        ),
        (
            lambda: _was_stage(
                parameters={
                    **ahv.area_home_values_operation_parameters(),
                    "knots_level": "region",
                }
            ),
            "reviewed operation",
        ),
        # The knots without the cells the step reads first.
        (
            lambda: _was_stage(
                artifacts=tuple(
                    {
                        "role": role,
                        "kind": "public_aggregate_reference",
                        "resource": resource,
                        "format": "json",
                        "runtime_sha256_required": True,
                    }
                    for role, resource in (
                        (ahv.KNOTS_ARTIFACT_ROLE, ahv.KNOTS_RESOURCE),
                        (
                            ahv.REGIONAL_REFERENCE_ARTIFACT_ROLE,
                            UK_REGIONAL_LAND_VALUES_RESOURCE,
                        ),
                    )
                )
            ),
            "artifacts",
        ),
        (
            lambda: _was_stage(
                parameters={
                    k: v
                    for k, v in ahv.area_home_values_operation_parameters().items()
                    if k != "cells"
                }
            ),
            "reviewed operation",
        ),
    ],
)
def test_a_half_declaration_is_refused(stage, fragment) -> None:
    with pytest.raises(ValueError, match=fragment) as caught:
        ahv.area_home_values_declared(stage())
    assert _no_data_digit(str(caught.value))


def test_a_repeated_declaration_is_refused() -> None:
    stage = _was_stage()
    repeated = replace(
        stage,
        operations=(
            *stage.operations,
            SourceOperationSpec(
                kind=ahv.AREA_HOME_VALUES_OPERATION_KIND,
                parameters=ahv.area_home_values_operation_parameters(),
            ),
        ),
    )
    with pytest.raises(ValueError, match="more than once"):
        ahv.area_home_values_declared(repeated)


def test_the_dense_roster_names_the_localisers_operation() -> None:
    """The dense line builds only on a spine whose WAS stage runs this
    operation, and whose housing shell runs its derive of council tax
    (spine_posture), so the roster's names are the localiser's and the
    shell's (microcosm#931)."""

    from microcosm.build.uk_runtime.geography_first_roster import (
        GEOGRAPHY_FIRST_OPERATIONS,
    )
    from microcosm.build.uk_runtime.spi_housing_council_tax import (
        UK_SPI_HOUSING_COUNCIL_TAX_DERIVE_KIND,
    )
    from microcosm.build.uk_runtime.spi_housing_shell import (
        UK_SPI_HOUSING_SHELL_STAGE_NAME,
    )
    from microcosm.build.uk_runtime.was_wealth import UK_WAS_WEALTH_STAGE_NAME

    assert dict(GEOGRAPHY_FIRST_OPERATIONS) == {
        UK_SPI_HOUSING_SHELL_STAGE_NAME: (UK_SPI_HOUSING_COUNCIL_TAX_DERIVE_KIND,),
        UK_WAS_WEALTH_STAGE_NAME: (ahv.AREA_HOME_VALUES_OPERATION_KIND,),
    }


def test_the_packaged_spec_pairs_the_localiser_with_the_upratings_denominator() -> None:
    """Form F (C-15) holds only where the WAS stage localises and the regional
    uprating divides by the kept draw: either alone lands England and Wales
    homes off their knots. The packaged spec declares both, and the stage that
    wrote Land Registry region values after the support copies is retired
    (microcosm#931)."""

    from microcosm.build.uk_runtime.regional_uprating import (
        declared_regional_reference_denominator,
    )

    stages = load_country_spec("uk").sources.stage_map()
    assert ahv.area_home_values_declared(stages["was_wealth"]) is True
    assert (
        declared_regional_reference_denominator(stages["regional_property_uprating"])
        == RANK_BASIS_COLUMN
    )
    assert "regional_home_values" not in stages
    # The uprating reads the kept draw after the WAS stage writes it.
    order = list(stages)
    assert order.index("was_wealth") < order.index("regional_property_uprating")


def test_the_knots_regions_are_england_and_wales_with_the_wales_country_code() -> None:
    """The evidence counts by the knots' region codes: England's nine regions
    and Wales by the country code the knots use (moved here with the constant
    when regional_home_values retired, microcosm#931)."""

    assert ahv.FRS_REGION_TO_KNOTS_REGION["WALES"] == "W92000004"
    assert "SCOTLAND" not in ahv.FRS_REGION_TO_KNOTS_REGION
    assert "NORTHERN_IRELAND" not in ahv.FRS_REGION_TO_KNOTS_REGION
    assert len(ahv.FRS_REGION_TO_KNOTS_REGION) == 10
    with pytest.raises(TypeError):
        ahv.FRS_REGION_TO_KNOTS_REGION["SCOTLAND"] = "S92000003"  # type: ignore[index]


def test_the_release_drops_the_rank_basis() -> None:
    """The draw the WAS stage keeps is a spine carrier: the release boundary
    drops it on both lines (microcosm#931)."""

    from microcosm.build.uk_runtime.national_frame import (
        UK_RELEASE_EXPORT_DROPPED_COLUMNS,
    )

    assert RANK_BASIS_COLUMN in UK_RELEASE_EXPORT_DROPPED_COLUMNS["household"]
    # The point kept beside it is a spine carrier too (microcosm#1815).
    assert SLICE_POINT_COLUMN in UK_RELEASE_EXPORT_DROPPED_COLUMNS["household"]


def test_the_release_boundary_drops_the_kept_draw_from_a_frame_carrying_it() -> None:
    """The release export of a frame whose households carry the kept draw
    leaves it out and keeps the main residence, and the frame it exported
    still carries it (microcosm#931)."""

    from microcosm.build.uk_runtime.national_frame import uk_release_export_frame

    household, drawn, weights = _household()
    frame = _frame(
        household.assign(
            main_residence_value=drawn,
            **{RANK_BASIS_COLUMN: drawn, SLICE_POINT_COLUMN: np.full(len(drawn), 0.5)},
        ),
        weights,
    )
    released = uk_release_export_frame(frame).table("household")
    assert RANK_BASIS_COLUMN not in released.columns
    assert SLICE_POINT_COLUMN not in released.columns
    assert "main_residence_value" in released.columns
    assert RANK_BASIS_COLUMN in frame.table("household").columns
    assert SLICE_POINT_COLUMN in frame.table("household").columns


# --- the kept point and the home read again (microcosm#1815) ---------------------------

#: The invented seats with a second seat in the North East and in Wales, so a
#: household of every England and Wales region here can be placed elsewhere.
_REREAD_SEATS = {
    **_SEATS,
    "E14000004": [80_000.0, 160_000.0, 320_000.0],
    "W07000002": [70_000.0, 210_000.0, 500_000.0],
}
_SEATS_BY_REGION = {
    "LONDON": ("E14000001", "E14000002"),
    "NORTH_EAST": ("E14000003", "E14000004"),
    "WALES": ("W07000001", "W07000002"),
    "SCOTLAND": ("S14000001", "S14000002"),
    "NORTHERN_IRELAND": ("N05000001", "N05000002"),
}
_TENURES = ("OWNED_OUTRIGHT", "OWNED_WITH_MORTGAGE", "RENT_PRIVATELY")


def _after_both_stages(rows, *, other=None):
    """Invented households after the area home values and the regional
    uprating: the table the high-value support stage reads, the uprating's
    factors, and the area home values' result. ``other`` is each row's
    property beside its home, 25,000 by default."""

    resources = _resources(_REREAD_SEATS)
    household, drawn, weights = _household(rows)
    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )
    beside = np.full(len(household), 25_000.0) if other is None else np.asarray(other)
    table = household.assign(
        main_residence_value=result.value,
        property_wealth=result.value + beside,
        **{
            RANK_BASIS_COLUMN: result.rank_basis,
            SLICE_POINT_COLUMN: result.slice_point,
        },
    )
    uprated = uprate_household_property_by_region(
        table, _REGIONAL, denominator_column=RANK_BASIS_COLUMN
    )
    factors = regional_reference_factors(
        uprated, _REGIONAL, denominator_column=RANK_BASIS_COLUMN
    )
    return uprated, factors, result, resources


def test_the_step_keeps_the_point_each_owner_read_its_knots_at() -> None:
    """The kept point is the slice uniform, in [0, 1), and it gives the stored
    value back: the knots read at it, divided by the region's factor."""

    resources = _resources()
    household, drawn, weights = _household()
    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )
    rank, _ = owner_slice_uniforms(
        key=household["household_id"].astype(str).to_numpy(dtype=object),
        cell=household["constituency_code"].astype(object).to_numpy(dtype=object),
        stratum=np.zeros(len(household), dtype=np.int64),
        tenure_type=household["tenure_type"].to_numpy(),
        value=drawn,
        weight=weights,
        stream=ahv.AREA_HOME_VALUES_STREAM,
    )
    assert _bits(result.slice_point).tolist() == _bits(rank).tolist()
    assert np.all((result.slice_point >= 0) & (result.slice_point < 1))
    expected, _ = _expected(household, drawn, weights, resources)
    knot, rewritten = localise_main_residence_values(
        u=result.slice_point,
        constituency_code=household["constituency_code"].to_numpy(dtype=object),
        tenure_type=household["tenure_type"].to_numpy(),
        value=drawn,
        knots=resources.knots,
    )
    assert np.array_equal(rewritten, result.rewritten)
    plain = rewritten & (knot < resources.knots.cap)
    assert _bits(result.value[plain]).tolist() == _bits(expected[plain]).tolist()


def test_the_factor_taken_after_the_uprating_is_the_factor_it_took() -> None:
    """The regional uprating leaves the owners and the kept draw as they were,
    so its factor, taken again on its own output, is bit for bit the one it
    multiplied by: the high-value support stage reads it there."""

    household, drawn, weights = _household()
    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=_resources()
    )
    table = household.assign(
        main_residence_value=result.value,
        property_wealth=result.value,
        **{RANK_BASIS_COLUMN: result.rank_basis},
    )
    before = regional_reference_factors(
        table, _REGIONAL, denominator_column=RANK_BASIS_COLUMN
    )
    after = regional_reference_factors(
        uprate_household_property_by_region(
            table, _REGIONAL, denominator_column=RANK_BASIS_COLUMN
        ),
        _REGIONAL,
        denominator_column=RANK_BASIS_COLUMN,
    )
    assert before and before == after


def _reread(uprated, factors, resources, *, rows, before, msoas_before=None):
    """The re-read with every row's former constituency ``before`` and former
    MSOA ``msoas_before``, by default the MSOA it holds now."""

    return ahv.reread_area_home_values(
        uprated,
        rows=rows,
        constituencies_before=before,
        msoas_before=(
            uprated["msoa_code"].to_numpy(dtype=object)
            if msoas_before is None
            else msoas_before
        ),
        factors=factors,
        resources=resources,
    )


def test_a_home_read_again_at_its_own_constituency_is_the_home_it_holds() -> None:
    """The law the re-read rests on: read again where it stands, an England
    and Wales owner's home is bit for bit the value the area home values and
    the regional uprating left it, a home at the cap among them, and its
    property total moves by no more than a rounding. So a copy placed in
    another constituency holds what a household of its point holds there."""

    uprated, factors, result, resources = _after_both_stages(_ROWS)
    everywhere = np.ones(len(uprated), dtype=bool)
    elsewhere = np.full(len(uprated), "E14009999", dtype=object)
    again = _reread(uprated, factors, resources, rows=everywhere, before=elsewhere)
    assert np.array_equal(again.reread, result.rewritten)
    stored = uprated["main_residence_value"].to_numpy(dtype=float)
    assert _bits(again.value).tolist() == _bits(stored).tolist()
    total = uprated["property_wealth"].to_numpy(dtype=float)
    assert np.allclose(again.property_wealth, total, rtol=1e-12, atol=0.0)
    kept = ~again.reread
    assert _bits(again.property_wealth[kept]).tolist() == _bits(total[kept]).tolist()


@settings(max_examples=60, deadline=None)
@given(data=st.data())
def test_a_moved_home_reads_its_new_constituencys_knots_at_its_kept_point(data) -> None:
    """Any invented households, any of them placed again in any constituency
    of their region: each England and Wales owner whose constituency changed
    holds its new constituency's knots at its kept point, to one rounding
    and never above the cap; its total keeps its other property; a row whose
    constituency did not change, a row not placed again, a renter, an owner
    without a home and every row in Scotland or Northern Ireland keep both
    columns bit for bit; and two homes of one region read at the same
    constituency keep the order of their points."""

    count = data.draw(st.integers(min_value=4, max_value=14))
    rows = []
    for index in range(count):
        region = data.draw(st.sampled_from(sorted(_SEATS_BY_REGION)))
        tenure = data.draw(st.sampled_from(_TENURES))
        owner = tenure != "RENT_PRIVATELY"
        draw = (
            data.draw(st.sampled_from((0.0, 90_000.0, 240_000.0, 610_000.0)))
            if owner
            else 0.0
        )
        rows.append(
            (
                index + 1,
                region,
                tenure,
                data.draw(st.sampled_from(_SEATS_BY_REGION[region])),
                data.draw(st.sampled_from(("frs", "spi"))),
                draw,
                data.draw(st.sampled_from((0.5, 1.0, 2.0, 3.5))),
            )
        )
    other = [float(data.draw(st.sampled_from((0.0, 12_500.0, 80_000.0)))) for _ in rows]
    uprated, factors, _, resources = _after_both_stages(tuple(rows), other=other)
    placed = np.array([data.draw(st.booleans()) for _ in rows], dtype=bool)
    before = uprated["constituency_code"].to_numpy(dtype=object)
    after = np.array(
        [
            data.draw(st.sampled_from(_SEATS_BY_REGION[row[1]])) if flag else seat
            for row, flag, seat in zip(rows, placed, before, strict=True)
        ],
        dtype=object,
    )
    moved_table = uprated.assign(
        constituency_code=pd.array(after, dtype="string"),
        msoa_code=pd.array([_msoa_of(code) for code in after], dtype="string"),
    )
    again = _reread(
        moved_table,
        factors,
        resources,
        rows=placed,
        before=before,
        msoas_before=uprated["msoa_code"].to_numpy(dtype=object),
    )

    region = np.array([row[1] for row in rows])
    value = uprated["main_residence_value"].to_numpy(dtype=float)
    total = uprated["property_wealth"].to_numpy(dtype=float)
    point = uprated[SLICE_POINT_COLUMN].to_numpy(dtype=float)
    expected_reread = (
        placed
        & np.isin(region, ["LONDON", "NORTH_EAST", "WALES"])
        & (after != before)
        & np.array([row[2] != "RENT_PRIVATELY" for row in rows])
        & (value > 0)
    )
    assert np.array_equal(again.reread, expected_reread)
    kept = ~expected_reread
    assert _bits(again.value[kept]).tolist() == _bits(value[kept]).tolist()
    assert _bits(again.property_wealth[kept]).tolist() == _bits(total[kept]).tolist()
    for row in np.flatnonzero(expected_reread):
        knot = float(np.interp(point[row], _GRID, _REREAD_SEATS[str(after[row])]))
        assert again.value[row] <= _CAP
        if region[row] in factors and knot < _CAP:
            assert abs(again.value[row] - knot) <= np.spacing(knot)
        elif region[row] not in factors:
            assert again.value[row] == knot
        assert np.isclose(
            again.property_wealth[row] - again.value[row],
            max(total[row] - value[row], 0.0),
            rtol=1e-9,
            atol=1e-6,
        )
    for left in np.flatnonzero(expected_reread):
        for right in np.flatnonzero(expected_reread):
            if (
                region[left] == region[right]
                and after[left] == after[right]
                and point[left] <= point[right]
            ):
                assert again.value[left] <= again.value[right]


def test_the_reread_refuses_what_it_cannot_read_naming_columns() -> None:
    uprated, factors, _, resources = _after_both_stages(_ROWS)
    everywhere = np.ones(len(uprated), dtype=bool)
    before = np.full(len(uprated), "E14009999", dtype=object)
    with pytest.raises(ValueError, match=SLICE_POINT_COLUMN) as missing:
        _reread(
            uprated.drop(columns=[SLICE_POINT_COLUMN]),
            factors,
            resources,
            rows=everywhere,
            before=before,
        )
    assert _no_data_digit(str(missing.value))
    with pytest.raises(
        ValueError, match="one flag, one former constituency and one former MSOA"
    ):
        _reread(uprated, factors, resources, rows=everywhere[:-1], before=before)
    with pytest.raises(ValueError, match="one former MSOA"):
        _reread(
            uprated,
            factors,
            resources,
            rows=everywhere,
            before=before,
            msoas_before=uprated["msoa_code"].to_numpy(dtype=object)[:-1],
        )
    # A point outside the unit interval on a row read again.
    off = uprated.assign(**{SLICE_POINT_COLUMN: 1.0})
    with pytest.raises(ValueError, match="unit interval") as outside:
        _reread(off, factors, resources, rows=everywhere, before=before)
    assert _no_data_digit(str(outside.value))
    # A placed household whose constituency is outside its region's nation.
    abroad = uprated.assign(
        constituency_code=pd.array(["S14000001"] * len(uprated), dtype="string")
    )
    with pytest.raises(ValueError, match="FRS region's nation"):
        _reread(abroad, factors, resources, rows=everywhere, before=before)
    # A constituency without knots.
    unknown = uprated.assign(
        constituency_code=pd.array(
            [
                "E14000777" if str(code).startswith("E") else code
                for code in uprated["constituency_code"]
            ],
            dtype="string",
        )
    )
    with pytest.raises(ValueError, match="No value knots"):
        _reread(unknown, factors, resources, rows=everywhere, before=before)


def test_nothing_placed_again_reads_nothing_again() -> None:
    uprated, factors, _, resources = _after_both_stages(_ROWS)
    none = np.zeros(len(uprated), dtype=bool)
    before = np.full(len(uprated), "E14009999", dtype=object)
    again = _reread(uprated, factors, resources, rows=none, before=before)
    assert not again.reread.any()
    for column, values in (
        ("main_residence_value", again.value),
        ("property_wealth", again.property_wealth),
    ):
        assert _bits(values).tolist() == _bits(uprated[column]).tolist()
    assert "array" not in repr(again)


def test_a_table_without_a_ranked_owner_takes_identity_uniforms() -> None:
    """Renters, owners without a home and owners outside England and Wales
    alone: no row is ranked, so the slices hold no cell and every row takes
    its identity uniform, where the cells' loop once refused an empty table
    of ranked rows (found by the property test of microcosm#1815)."""

    rows = tuple(row for row in _ROWS if row[0] in (3, 8, 9, 10, 11))
    household, drawn, weights = _household(rows)
    rank, receipt = owner_slice_uniforms(
        key=household["household_id"].astype(str).to_numpy(dtype=object),
        cell=household["constituency_code"].astype(object).to_numpy(dtype=object),
        stratum=np.zeros(len(household), dtype=np.int64),
        tenure_type=household["tenure_type"].to_numpy(),
        value=drawn,
        weight=weights,
        stream=ahv.AREA_HOME_VALUES_STREAM,
    )
    assert receipt["ranked_rows"] == 0 and receipt["cells"] == 0
    assert np.all((rank >= 0) & (rank < 1))
    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=_resources()
    )
    assert not result.rewritten.any()
    assert _bits(result.value).tolist() == _bits(drawn).tolist()


# --- the (MSOA, council tax band) key (microcosm#1521) ---------------------------------

#: The illustrative cells' own grid, unlike the knots', as the value block's
#: 13 points are unlike the constituency knots'.
_CELL_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
#: Illustrative cells: two bands of a London MSOA, the second reaching the cap
#: at its top point; a North East MSOA's band D; a Welsh MSOA's band B, which
#: no default toy row holds; and a London cell without owner-occupied homes.
_CELLS = {
    ("E02000002", "D"): [210_000.0, 260_000.0, 320_000.0, 400_000.0, 700_000.0],
    ("E02000002", "F"): [400_000.0, 500_000.0, 650_000.0, 900_000.0, _CAP],
    ("E02000003", "D"): [90_000.0, 110_000.0, 130_000.0, 170_000.0, 250_000.0],
    ("W02000001", "B"): [60_000.0, 75_000.0, 95_000.0, 120_000.0, 160_000.0],
    ("E02000001", "D"): [300_000.0, 350_000.0, 420_000.0, 600_000.0, 900_000.0],
}
_WITHOUT_OWNER_HOMES = {("E02000001", "D"): 0.0}


def _cell_resources(cells=None, *, owner_share=None, private_count=None):
    return toy_area_home_values_resources(
        _SEATS,
        _REGIONAL,
        grid=_GRID,
        cap=_CAP,
        cells=_CELLS if cells is None else cells,
        cell_grid=_CELL_GRID,
        owner_share=_WITHOUT_OWNER_HOMES if owner_share is None else owner_share,
        private_count=private_count,
    )


def _cell_keys(household: pd.DataFrame) -> np.ndarray:
    def text(column: str) -> np.ndarray:
        return np.asarray(household[column].astype(object).to_numpy()).astype(str)

    return np.char.add(np.char.add(text("msoa_code"), "|"), text("council_tax_band"))


def _draw_cells(household: pd.DataFrame, reads_cell: np.ndarray) -> np.ndarray:
    """Each cell reader's area draw cell, read off the draw's own inputs
    (``uk_draw_inputs``): its region, its decile input and its band input,
    so the decile is missing on an SPI copy and where none is observed; ""
    on every other row. The draw reads a copy off the support channel's
    lineage, so the frame gains the copies' ordinals and invented geography
    keys. Each label opens with "E", which ``owner_slice_uniforms`` ranks."""

    copies = household["household_support_channel"].eq("spi").to_numpy(dtype=bool)
    inputs = uk_draw_inputs(
        household.assign(
            **{
                IDENTITY_COLUMN: pd.Series(
                    [f"invented-key-{row}" for row in range(len(household))],
                    index=household.index,
                    dtype=pd.StringDtype(storage="python"),
                ),
                "household_support_clone_index": copies.astype(np.int64),
            }
        )
    )

    def text(column: str) -> list[str]:
        return [
            "" if pd.isna(value) else str(value) for value in inputs[column].tolist()
        ]

    labels = [
        f"E|{region}|{decile}|{band}"
        for region, decile, band in zip(
            text(REGION_COLUMN),
            text(DECILE_INPUT_COLUMN),
            text(BAND_INPUT_COLUMN),
            strict=True,
        )
    ]
    return np.where(reads_cell, np.asarray(labels, dtype=object), "").astype(object)


def _expected_on_cells(household, drawn, weights, resources, reads_cell):
    """The rows that read their cell, from the public helpers: the slice
    uniform among the owners reading a cell in their area draw cell
    (:func:`_draw_cells`) and clone, their own cell's knots read there on its
    grid, divided by the region's factor."""

    clone = (
        household["household_clone_index"].to_numpy(dtype=np.int64)
        if "household_clone_index" in household.columns
        else np.zeros(len(household), dtype=np.int64)
    )
    rank, _ = owner_slice_uniforms(
        key=household["household_id"].astype(str).to_numpy(dtype=object),
        cell=_draw_cells(household, reads_cell),
        stratum=clone,
        tenure_type=household["tenure_type"].to_numpy(),
        value=drawn,
        weight=weights,
        stream=ahv.AREA_HOME_VALUES_STREAM,
    )
    cells = resources.cells
    knot = np.full(len(household), np.nan)
    for row in np.flatnonzero(reads_cell):
        index = int(cells.keys.get_loc(_cell_keys(household)[row]))
        knot[row] = float(
            np.interp(rank[row], cells.values.knot_grid, cells.values.knots[index])
        )
    columns = [
        column
        for column in ("region", "household_support_channel", "household_clone_index")
        if column in household.columns
    ]
    factors = regional_reference_factors(
        household.loc[:, columns].assign(main_residence_value=drawn), _REGIONAL
    )
    region = household["region"].to_numpy()
    expected = knot.copy()
    for name, factor in factors.items():
        rows = reads_cell & (region == name)
        expected[rows] = knot[rows] / factor
    return expected, knot, rank


def test_an_owner_reads_its_cells_knots_and_every_other_falls_back_to_v2() -> None:
    """The London owners of E02000002's band D and the North East owners of
    E02000003's band D read their cell's knots at their slice of their area
    draw cell: the London survey owner and the London SPI copy, which the
    draw reads no decile on, rank alone, and the two North East owners share
    their region, decile and band. The owner whose cell holds no
    owner-occupied home and the Welsh owner whose cell the block lacks read
    their constituency as method v2 did, bit for bit. Every other row keeps
    its draw."""

    household, drawn, weights = _household()
    resources = _cell_resources()
    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )

    ids = household["household_id"].to_numpy()
    reads_cell = np.isin(ids, (2, 4, 5, 6))
    sources = dict(zip(ids.tolist(), result.source.tolist(), strict=True))
    assert {i: sources[i] for i in (1, 2, 4, 5, 6, 7)} == {
        1: ahv.HOME_VALUE_SOURCES.index("constituency_cell_without_owner_homes") + 1,
        2: 1,
        4: 1,
        5: 1,
        6: 1,
        7: ahv.HOME_VALUE_SOURCES.index("constituency_cell_missing") + 1,
    }
    assert sorted(ids[result.rewritten].tolist()) == list(_ENGLAND_WALES_OWNERS)
    on_cells, knot, rank = _expected_on_cells(
        household, drawn, weights, resources, reads_cell
    )
    assert (
        _bits(result.value[reads_cell]).tolist() == _bits(on_cells[reads_cell]).tolist()
    )
    assert (
        _bits(result.slice_point[reads_cell]).tolist()
        == _bits(rank[reads_cell]).tolist()
    )
    v2, _ = _expected(household, drawn, weights, resources)
    falls_back = result.rewritten & ~reads_cell
    assert falls_back.sum() == 2
    assert _bits(result.value[falls_back]).tolist() == _bits(v2[falls_back]).tolist()
    kept = ~result.rewritten
    assert _bits(result.value[kept]).tolist() == _bits(drawn[kept]).tolist()
    # The North East owners at weights 3 and 1 hold [0, 0.75) and [0.75, 1)
    # of their cell: they read between its first and fourth knots and
    # between its fourth and fifth.
    north_east = household["region"].to_numpy() == "NORTH_EAST"
    low, high = knot[north_east].tolist()
    assert 90_000.0 <= low < 170_000.0 <= high < 250_000.0

    evidence = result.evidence()
    assert evidence["sources_by_home_value_source"] == {
        "msoa_band_cell": "3-9",
        "constituency_band_not_observed": 0,
        "constituency_cell_missing": "<3",
        "constituency_cell_without_owner_homes": "<3",
    }
    assert evidence["cells_sha256"] == resources.cells_sha256
    assert evidence["ranking"] == {
        "rank_basis": "weighted_slice_within_region_imd_decile_band_and_clone",
        "fallback_rank_basis": "weighted_slice_within_constituency_and_clone",
    }
    # Three groups: London's decile 4 and band D, London's band D without a
    # decile (the SPI copy) and the North East's decile 4 and band D. Two
    # sources rank alone and two share a group, so the share prints the band.
    assert evidence["cell_rank"] == {
        "groups": "3-9",
        "ranked_sources": "3-9",
        "sources_alone_in_group": "<3",
        "share_alone_in_group": "<3",
    }


def test_a_band_the_survey_did_not_give_reads_the_constituency() -> None:
    """An owner whose band is a placeholder (council_tax_band_observed false)
    reads its constituency even where its placeholder's cell exists, and the
    owner left alone in its area draw cell takes the whole slice."""

    household, drawn, weights = _household(observed=[row[0] != 2 for row in _ROWS])
    resources = _cell_resources()
    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )
    ids = household["household_id"].to_numpy()
    by_id = dict(zip(ids.tolist(), result.source.tolist(), strict=True))
    assert (
        by_id[2] == ahv.HOME_VALUE_SOURCES.index("constituency_band_not_observed") + 1
    )
    assert by_id[4] == 1
    v2, _ = _expected(household, drawn, weights, resources)
    row = ids == 2
    assert _bits(result.value[row]).tolist() == _bits(v2[row]).tolist()
    reads_cell = np.isin(ids, (4, 5, 6))
    on_cells, _, _ = _expected_on_cells(
        household, drawn, weights, resources, reads_cell
    )
    assert (
        _bits(result.value[reads_cell]).tolist() == _bits(on_cells[reads_cell]).tolist()
    )
    assert (
        result.evidence()["sources_by_home_value_source"][
            "constituency_band_not_observed"
        ]
        == "<3"
    )


def test_an_spi_copy_uses_its_draw_regardless_of_its_parents_flag() -> None:
    household, drawn, weights = _household()
    resources = _cell_resources()
    spi = household["household_support_channel"] == "spi"
    before = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )
    household.loc[spi, "council_tax_band_observed"] = False
    after = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )
    assert after.source[spi].tolist() == [1]
    np.testing.assert_array_equal(_bits(after.value), _bits(before.value))
    assert after.evidence() == before.evidence()


def test_geographic_clone_zero_takes_the_one_clone_values_off_the_cells() -> None:
    """Ranked within its area draw cell and clone, geographic clone 0 of K
    clones takes the one-clone frame's values off the cells too, whatever the
    other clones draw and wherever they sit."""

    household, drawn, weights = _household(
        band=["F" if row[0] == 4 else "D" for row in _ROWS]
    )
    resources = _cell_resources()
    one = ahv.localise_area_home_values(household, weights, drawn, resources=resources)
    assert (one.source == 1).sum() == 4
    k = 3
    rng = np.random.default_rng(1521)
    tables, draws = [], []
    for clone in range(k):
        table = household.assign(
            household_clone_index=np.full(len(household), clone, dtype=np.int64)
        )
        draw = drawn
        if clone:
            table = table.assign(household_id=table["household_id"] + 100 * clone)
            table["council_tax_band"] = rng.choice(["D", "F"], len(table))
            draw = np.where(drawn > 0, drawn * rng.uniform(0.5, 1.5, len(drawn)), 0.0)
        tables.append(table)
        draws.append(draw)
    many_household = pd.concat(tables, ignore_index=True)
    many = ahv.localise_area_home_values(
        many_household,
        np.tile(weights / k, k),
        np.concatenate(draws),
        resources=resources,
    )
    zero = many_household["household_clone_index"].to_numpy() == 0
    np.testing.assert_allclose(many.value[zero], one.value, rtol=1e-12, atol=0)
    assert many.source[zero].tolist() == one.source.tolist()


def test_a_home_at_its_cells_cap_comes_back_at_most_at_the_cap() -> None:
    """A cell whose knots reach the cap from a point below the top reads the
    cap there, and the uprating returns it to the cap or a few roundings
    below, never above, as the constituency knots' cap rule holds."""

    rows = tuple(
        (20 + index, "LONDON", "OWNED_OUTRIGHT", "E14000002", "frs", value, 1.0)
        for index, value in enumerate((300_000.0, 400_000.0, 500_000.0, 900_000.0))
    )
    household, drawn, weights = _household(rows)
    cells = {("E02000002", "D"): [400_000.0, 500_000.0, _CAP, _CAP, _CAP]}
    resources = _cell_resources(cells, owner_share={})
    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )
    uprated = uprate_household_property_by_region(
        household.assign(
            main_residence_value=result.value,
            property_wealth=result.value,
            **{RANK_BASIS_COLUMN: result.rank_basis},
        ),
        _REGIONAL,
        denominator_column=RANK_BASIS_COLUMN,
    )
    landed = uprated["main_residence_value"].to_numpy()
    # The two owners ranked from the median up read the cap.
    assert result.sources_at_cap == 2
    assert np.all(landed <= _CAP)
    assert np.all(landed[2:] >= _CAP - 4 * np.spacing(_CAP))


def _cell_owner_rows(data, *, count, regions):
    """Invented households of ``regions``: owners and renters, some without a
    home, on the toy MSOAs and bands and a few IMD deciles, the unobserved
    code included, with draws that tie."""

    msoas = {
        "LONDON": (("E14000001", "E02000001"), ("E14000002", "E02000002")),
        "NORTH_EAST": (("E14000003", "E02000003"),),
        "WALES": (("W07000001", "W02000001"),),
        "SCOTLAND": (("S14000001", "S02000001"),),
        "NORTHERN_IRELAND": (("N05000001", None),),
    }
    rows, msoa, band, observed, decile, clone = [], [], [], [], [], []
    for index in range(count):
        region = data.draw(st.sampled_from(regions))
        seat, area = data.draw(st.sampled_from(msoas[region]))
        tenure = data.draw(st.sampled_from(_TENURES))
        draw = (
            data.draw(st.sampled_from((0.0, 90_000.0, 240_000.0, 240_000.0, 610_000.0)))
            if tenure != "RENT_PRIVATELY"
            else 0.0
        )
        rows.append(
            (
                index + 1,
                region,
                tenure,
                seat,
                data.draw(st.sampled_from(("frs", "spi"))),
                draw,
                data.draw(st.sampled_from((0.25, 0.5, 1.0, 2.0, 3.5))),
            )
        )
        msoa.append(pd.NA if area is None else area)
        band.append(data.draw(st.sampled_from(("B", "D", "F"))))
        observed.append(data.draw(st.booleans()) or data.draw(st.booleans()))
        decile.append(data.draw(st.sampled_from((0, 1, 1, 10))))
        # The first row is clone 0's, so the clones run 0 to K - 1.
        clone.append(data.draw(st.sampled_from((0, 0, 1))) if index else 0)
    household, drawn, weights = _household(
        tuple(rows), band=band, observed=observed, decile=decile
    )
    household["msoa_code"] = pd.array(msoa, dtype="string")
    household["household_clone_index"] = np.asarray(clone, dtype=np.int64)
    household["household_id"] = (
        household["household_id"] + household["household_clone_index"] * 10**9
    )
    return household, drawn, weights


@settings(max_examples=60, deadline=None)
@given(data=st.data())
def test_owners_read_inside_their_cell_in_rank_order_and_nothing_else_moves(
    data,
) -> None:
    """Any invented households on the illustrative cells: each owner that
    reads its cell takes the slice point of its area draw cell and clone,
    whichever MSOA it drew, and lands, after the uprating, inside its own
    cell's value range and never above the cap; within an area draw cell and
    clone a higher draw holds a higher point, and within a cell a higher
    point holds a value no lower; every row that is not an England and Wales
    owner with a home keeps its draw bit for bit; and the values, sources
    and evidence do not depend on the row order."""

    household, drawn, weights = _cell_owner_rows(
        data,
        count=data.draw(st.integers(min_value=4, max_value=16)),
        regions=sorted(_SEATS_BY_REGION),
    )
    resources = _cell_resources()
    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )
    uprated = uprate_household_property_by_region(
        household.assign(
            main_residence_value=result.value,
            property_wealth=result.value,
            **{RANK_BASIS_COLUMN: result.rank_basis},
        ),
        _REGIONAL,
        denominator_column=RANK_BASIS_COLUMN,
    )["main_residence_value"].to_numpy(dtype=float)
    keys = _cell_keys(household)
    cells = resources.cells
    eligible = (
        household["council_tax_band_observed"]
        | household["household_support_channel"].eq("spi")
    ).to_numpy()
    owners = household["tenure_type"].str.startswith("OWNED").to_numpy() & (drawn > 0)
    reads_cell = owners & eligible & np.isin(keys, cells.keys[cells.owner_homes > 0])
    np.testing.assert_array_equal(result.source == 1, reads_cell)
    _, _, expected_rank = _expected_on_cells(
        household, drawn, weights, resources, reads_cell
    )
    np.testing.assert_array_equal(
        result.slice_point[reads_cell], expected_rank[reads_cell]
    )
    for row in np.flatnonzero(reads_cell):
        knots = cells.values.knots[int(cells.keys.get_loc(keys[row]))]
        low, high = float(knots[0]), float(knots[-1])
        assert low - 4 * np.spacing(low) <= uprated[row] <= high + np.spacing(high)
        assert uprated[row] <= _CAP
    clone = household["household_clone_index"].to_numpy()
    point = result.slice_point
    groups = _draw_cells(household, reads_cell)
    for left in np.flatnonzero(reads_cell):
        for right in np.flatnonzero(reads_cell):
            if clone[left] != clone[right]:
                continue
            if groups[left] == groups[right] and drawn[left] < drawn[right]:
                assert point[left] < point[right]
            if keys[left] == keys[right] and point[left] < point[right]:
                assert uprated[left] <= uprated[right]
    in_england_wales = np.isin(
        household["region"].to_numpy(), list(ahv.FRS_REGION_TO_KNOTS_REGION)
    )
    assert np.array_equal(result.rewritten, owners & in_england_wales)
    kept = ~(owners & in_england_wales)
    assert _bits(result.value[kept]).tolist() == _bits(drawn[kept]).tolist()
    assert _bits(result.rank_basis).tolist() == _bits(drawn).tolist()
    assert (result.source[kept] == 0).all()

    order = np.asarray(
        data.draw(st.permutations(list(range(len(household))))), dtype=np.int64
    )
    shuffled = ahv.localise_area_home_values(
        household.iloc[order].reset_index(drop=True),
        weights[order],
        drawn[order],
        resources=resources,
    )
    assert _bits(shuffled.value).tolist() == _bits(result.value[order]).tolist()
    assert _bits(shuffled.slice_point).tolist() == _bits(point[order]).tolist()
    assert shuffled.source.tolist() == result.source[order].tolist()
    assert shuffled.evidence() == result.evidence()


@settings(max_examples=60, deadline=None)
@given(
    data=st.data(),
    count=st.integers(min_value=1, max_value=40),
)
def test_owners_reproduce_the_stored_cell_mean_within_slice_error(data, count) -> None:
    """Owners of one cell whose weights add up to the cell's owner-occupied
    homes (private count times owner share), and who make up their whole area
    draw cell, hold, after the uprating, a weighted mean within the stated
    tolerance of the cell's mean_value. The illustrative population follows
    its piecewise-linear quantile curve.

    The tolerance: each owner's point lies inside its own slice of the cell's
    weight, and the knots never fall, so each owner's term is off its slice's
    share of the integral by at most its share times the rise of the knots
    across its slice; the sum is at most the largest owner's share times the
    knots' whole rise, plus roundings."""

    knots = sorted(
        data.draw(
            st.lists(
                st.floats(min_value=50_000.0, max_value=_CAP),
                min_size=len(_CELL_GRID),
                max_size=len(_CELL_GRID),
            )
        )
    )
    private_count = data.draw(st.floats(min_value=50.0, max_value=5_000.0))
    owner_share = data.draw(st.floats(min_value=0.05, max_value=1.0))
    owner_homes = private_count * owner_share
    raw = np.asarray(
        data.draw(
            st.lists(
                st.floats(min_value=0.05, max_value=10.0),
                min_size=count,
                max_size=count,
            )
        ),
        dtype=float,
    )
    weights = raw / raw.sum() * owner_homes
    drawn = np.asarray(
        data.draw(
            st.lists(
                st.sampled_from((100_000.0, 250_000.0, 250_000.0, 400_000.0)),
                min_size=count,
                max_size=count,
            )
        ),
        dtype=float,
    )
    rows = tuple(
        (index + 1, "LONDON", "OWNED_OUTRIGHT", "E14000002", "frs", drawn[index], 1.0)
        for index in range(count)
    )
    household, _, _ = _household(rows)
    cell = ("E02000002", "D")
    resources = _cell_resources(
        {cell: knots},
        owner_share={cell: owner_share},
        private_count={cell: private_count},
    )
    assert float(resources.cells.owner_homes[0]) == pytest.approx(weights.sum())

    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )
    assert (result.source == 1).all()
    uprated = uprate_household_property_by_region(
        household.assign(
            main_residence_value=result.value,
            property_wealth=result.value,
            **{RANK_BASIS_COLUMN: result.rank_basis},
        ),
        _REGIONAL,
        denominator_column=RANK_BASIS_COLUMN,
    )["main_residence_value"].to_numpy(dtype=float)
    target = resources.cells.values.mean_value[0]
    held = np.average(uprated, weights=weights)
    tolerance = weights.max() / owner_homes * (knots[-1] - knots[0])
    assert abs(held - target) <= tolerance + 1e-9 * target


def test_an_owner_ranks_in_its_area_draw_cell_whichever_msoa_it_drew() -> None:
    """The review's case (microcosm#2117): owners of one region, decile and
    band rank together across the MSOAs they drew, so an owner alone in its
    cell still takes the point its draw sets. Four London survey owners of
    decile 4 and band D, two in each of two cells, hold the four quarters of
    their group's weight in draw order. An owner of another decile ranks
    alone and moves none of them; an SPI copy and an owner whose decile the
    survey did not observe rank together, in their region and band, as the
    area draw has them."""

    rows = (
        (31, "LONDON", "OWNED_OUTRIGHT", "E14000001", "frs", 100_000.0, 1.0),
        (32, "LONDON", "OWNED_OUTRIGHT", "E14000001", "frs", 300_000.0, 1.0),
        (33, "LONDON", "OWNED_OUTRIGHT", "E14000002", "frs", 200_000.0, 1.0),
        (34, "LONDON", "OWNED_OUTRIGHT", "E14000002", "frs", 400_000.0, 1.0),
        (35, "LONDON", "OWNED_OUTRIGHT", "E14000001", "frs", 250_000.0, 1.0),
        (36, "LONDON", "OWNED_OUTRIGHT", "E14000002", "spi", 500_000.0, 1.0),
        (37, "LONDON", "OWNED_OUTRIGHT", "E14000001", "frs", 150_000.0, 1.0),
    )
    household, drawn, weights = _household(rows, decile=[4, 4, 4, 4, 9, 4, 0])
    resources = _cell_resources(owner_share={})
    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )
    assert (result.source == 1).all()
    point = dict(
        zip(
            household["household_id"].tolist(), result.slice_point.tolist(), strict=True
        )
    )
    # In draw order 31, 33, 32 and 34: each holds its quarter of the group.
    for row_id, quarter in ((31, 0), (33, 1), (32, 2), (34, 3)):
        assert quarter / 4 <= point[row_id] < (quarter + 1) / 4
    # The SPI copy's decile is not read, so it ranks with the owner of no
    # observed decile: the higher draw takes the upper half.
    assert 0.0 <= point[37] < 0.5 <= point[36] < 1.0
    without = ahv.localise_area_home_values(
        household.iloc[[0, 1, 2, 3, 5, 6]].reset_index(drop=True),
        weights[[0, 1, 2, 3, 5, 6]],
        drawn[[0, 1, 2, 3, 5, 6]],
        resources=resources,
    )
    kept = np.asarray([0, 1, 2, 3, 5, 6])
    assert (
        _bits(without.slice_point).tolist() == _bits(result.slice_point[kept]).tolist()
    )
    assert result.evidence()["cell_rank"] == {
        "groups": "3-9",
        "ranked_sources": "3-9",
        "sources_alone_in_group": "<3",
        "share_alone_in_group": "<3",
    }


@settings(max_examples=60, deadline=None)
@given(data=st.data())
def test_the_cell_rank_receipt_counts_clone_zeros_groups_and_lone_sources(
    data,
) -> None:
    """Any invented households on the illustrative cells: the receipt counts
    the area draw cells clone 0's cell readers of positive weight rank in,
    the distinct sources it ranks, and the sources with a row alone in its
    group, rounded as receipt_counts rounds them; it gives the share alone
    only where neither the sources alone nor those sharing a group print in
    a band."""

    household, drawn, weights = _cell_owner_rows(
        data,
        count=data.draw(st.integers(min_value=4, max_value=16)),
        regions=sorted(_SEATS_BY_REGION),
    )
    if data.draw(st.booleans()):
        weights = np.where(np.arange(len(weights)) % 3 == 0, 0.0, weights)
    resources = _cell_resources()
    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )
    reads_cell = result.source == 1
    groups = _draw_cells(household, reads_cell)
    ranked = (
        reads_cell
        & (household["household_clone_index"].to_numpy() == 0)
        & (weights > 0)
    )
    labels, members = np.unique(groups[ranked].astype(str), return_counts=True)
    alone = ranked & np.isin(groups.astype(str), labels[members == 1])
    sources = household["source_household_id"].to_numpy()
    ranked_sources = distinct_count(sources, ranked, weights)
    alone_sources = distinct_count(sources, alone, weights)
    sharing_sources = distinct_count(sources, ranked & ~alone, weights)
    printed_alone = rounded_count(alone_sources)
    given = (
        alone_sources > 0
        and not isinstance(printed_alone, str)
        and not isinstance(rounded_count(sharing_sources), str)
    )
    assert result.evidence()["cell_rank"] == {
        "groups": rounded_count(len(labels)),
        "ranked_sources": rounded_count(ranked_sources),
        "sources_alone_in_group": printed_alone,
        "share_alone_in_group": (
            floored_share(alone_sources / ranked_sources) if given else printed_alone
        ),
    }


def test_the_cell_rank_gives_its_share_only_past_the_bands() -> None:
    """Ten London owners rank alone, one in each decile of band D, and ten
    share band F's decile 5: neither count prints in a band, so the receipt
    gives the share alone, floored. With one owner fewer sharing, the
    sharing count prints in a band, and the receipt prints the sources alone
    in place of the share, so it narrows no banded count."""

    rows = tuple(
        (100 + index, "LONDON", "OWNED_OUTRIGHT", "E14000002", "frs", value, 1.0)
        for index, value in enumerate(
            [200_000.0 + 10_000.0 * index for index in range(20)]
        )
    )
    band = ["D"] * 10 + ["F"] * 10
    decile = list(range(1, 11)) + [5] * 10
    household, drawn, weights = _household(rows, band=band, decile=decile)
    resources = _cell_resources()
    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )
    assert (result.source == 1).all()
    assert result.evidence()["cell_rank"] == {
        "groups": 10,
        "ranked_sources": 20,
        "sources_alone_in_group": 10,
        "share_alone_in_group": 0.5,
    }
    fewer = ahv.localise_area_home_values(
        household.iloc[:-1].reset_index(drop=True),
        weights[:-1],
        drawn[:-1],
        resources=resources,
    )
    assert fewer.evidence()["cell_rank"] == {
        "groups": 10,
        "ranked_sources": 20,
        "sources_alone_in_group": 10,
        "share_alone_in_group": 10,
    }


def test_a_moved_copy_reads_its_new_cell_and_a_copy_whose_key_held_keeps_its_home():
    """The re-read keys on the cell: a copy whose MSOA changed reads its new
    cell at its kept point; a copy whose constituency changed but whose cell
    did not keeps its home bit for bit; a copy moved to an MSOA whose cell
    the block lacks reads its new constituency. A copy keeps its parent's
    band and flag."""

    rows = (
        (1, "LONDON", "OWNED_OUTRIGHT", "E14000002", "frs", 450_000.0, 1.0),
        (2, "LONDON", "OWNED_OUTRIGHT", "E14000002", "frs", 300_000.0, 2.0),
        (3, "LONDON", "OWNED_WITH_MORTGAGE", "E14000002", "frs", 380_000.0, 1.0),
    )
    #: A second London MSOA's band D cell, in the other London seat.
    new_cell = [500_000.0, 560_000.0, 640_000.0, 800_000.0, 1_100_000.0]
    resources = _cell_resources({**_CELLS, ("E02000004", "D"): new_cell})
    household, drawn, weights = _household(rows)
    result = ahv.localise_area_home_values(
        household, weights, drawn, resources=resources
    )
    assert (result.source == 1).all()
    table = household.assign(
        main_residence_value=result.value,
        property_wealth=result.value + 10_000.0,
        **{
            RANK_BASIS_COLUMN: result.rank_basis,
            SLICE_POINT_COLUMN: result.slice_point,
        },
    )
    uprated = uprate_household_property_by_region(
        table, _REGIONAL, denominator_column=RANK_BASIS_COLUMN
    )
    factors = regional_reference_factors(
        uprated, _REGIONAL, denominator_column=RANK_BASIS_COLUMN
    )
    msoas_before = uprated["msoa_code"].to_numpy(dtype=object)
    before = uprated["constituency_code"].to_numpy(dtype=object)
    moved = uprated.assign(
        # Row 1 into an MSOA whose band D cell the block lacks: its new
        # constituency. Row 2 into the other London seat with its MSOA, so its
        # cell unchanged. Row 3 stays put.
        msoa_code=pd.array(["E02000005", "E02000002", "E02000002"], dtype="string"),
        constituency_code=pd.array(
            ["E14000001", "E14000001", "E14000002"], dtype="string"
        ),
    )
    again = ahv.reread_area_home_values(
        moved,
        rows=np.array([True, True, True]),
        constituencies_before=before,
        msoas_before=msoas_before,
        factors=factors,
        resources=resources,
    )
    assert again.reread.tolist() == [True, False, False]
    value = uprated["main_residence_value"].to_numpy(dtype=float)
    assert _bits(again.value[1:]).tolist() == _bits(value[1:]).tolist()
    point = uprated[SLICE_POINT_COLUMN].to_numpy(dtype=float)
    knot = float(np.interp(point[0], _GRID, _SEATS["E14000001"]))
    assert again.value[0] <= _CAP
    assert abs(again.value[0] - knot) <= 4 * np.spacing(knot)
    # Into E02000004 instead, whose band D cell the block holds: the copy
    # reads that cell.
    into_cell = moved.assign(
        msoa_code=pd.array(["E02000004", "E02000002", "E02000002"], dtype="string"),
    )
    cell_read = ahv.reread_area_home_values(
        into_cell,
        rows=np.array([True, False, False]),
        constituencies_before=before,
        msoas_before=msoas_before,
        factors=factors,
        resources=resources,
    )
    assert cell_read.reread.tolist() == [True, False, False]
    on_cell = float(np.interp(point[0], _CELL_GRID, new_cell))
    assert abs(cell_read.value[0] - on_cell) <= 4 * np.spacing(on_cell)
    assert cell_read.cells_sha256 == resources.cells_sha256


def test_the_cells_and_the_knots_on_different_price_bases_are_refused() -> None:
    import json as _json

    from test_support.microcosm_build.uk_area_home_values import toy_cells_payload

    with pytest.raises(ValueError, match="one price basis"):
        ahv.load_area_home_values_resources(
            cells=_json.dumps(
                toy_cells_payload({}, grid=_CELL_GRID, cap=_CAP, basis_year=2023)
            ).encode(),
            knots=_json.dumps(_knots_payload()).encode(),
            regional_reference=_json.dumps(_REGIONAL).encode(),
        )


def test_a_band_flag_that_is_not_boolean_and_an_msoa_abroad_are_refused() -> None:
    household, drawn, weights = _household()
    with pytest.raises(ValueError, match="complete boolean column"):
        ahv.localise_area_home_values(
            household.assign(council_tax_band_observed=1),
            weights,
            drawn,
            resources=_cell_resources(),
        )
    with pytest.raises(ValueError, match="council_tax_band"):
        ahv.localise_area_home_values(
            household.drop(columns=["council_tax_band"]),
            weights,
            drawn,
            resources=_cell_resources(),
        )
    incomplete = household["council_tax_band_observed"].astype("boolean")
    incomplete.iloc[0] = pd.NA
    with pytest.raises(ValueError, match="complete boolean column"):
        ahv.localise_area_home_values(
            household.assign(council_tax_band_observed=incomplete),
            weights,
            drawn,
            resources=_cell_resources(),
        )
    abroad = household.copy()
    abroad.loc[0, "msoa_code"] = "S02000001"
    with pytest.raises(ValueError, match="'msoa_code' in its FRS region's nation"):
        ahv.localise_area_home_values(
            abroad, weights, drawn, resources=_cell_resources()
        )


def test_the_unused_toy_msoa_is_no_toy_households() -> None:
    """The default block's one cell is in an MSOA no toy row holds, so the
    default resources read every owner off its constituency."""

    household, _, _ = _household()
    assert TOY_UNUSED_MSOA not in set(household["msoa_code"].dropna().astype(str))


def test_the_release_keeps_the_band_flag_and_drops_the_kept_point() -> None:
    """The release keeps FRS flags and marks drawn SPI bands as unobserved.

    The WAS stage's two carriers still leave at the boundary (microcosm#1521).
    """

    from microcosm.build.uk_runtime.national_frame import (
        UK_RELEASE_EXPORT_DROPPED_COLUMNS,
        uk_release_export_frame,
    )
    from microcosm.build.uk_runtime.terminal_gates import (
        UK_ALLOWED_EXTRA_EXPORT_COLUMNS,
    )

    assert (
        "council_tax_band_observed"
        not in UK_RELEASE_EXPORT_DROPPED_COLUMNS["household"]
    )
    assert "household.council_tax_band_observed" in UK_ALLOWED_EXTRA_EXPORT_COLUMNS
    household, drawn, weights = _household()
    flag = "council_tax_band_observed"
    household.loc[household["household_id"] == 1, flag] = False
    spi = household["household_support_channel"].eq("spi")
    original = household[flag].copy()
    assert original[spi].any()
    frame = _frame(
        household.assign(
            main_residence_value=drawn,
            **{RANK_BASIS_COLUMN: drawn, SLICE_POINT_COLUMN: np.full(len(drawn), 0.5)},
        ),
        weights,
    )
    exported = uk_release_export_frame(frame, line="national")
    released = exported.table("household")
    assert released[flag].tolist() == original.mask(spi, False).tolist()
    assert frame.table("household")[flag].equals(original)
    assert uk_release_export_frame(exported, line="national") is exported
    assert RANK_BASIS_COLUMN not in released.columns
    assert SLICE_POINT_COLUMN not in released.columns
