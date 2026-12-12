"""The array area draw gives the row-by-row draw's areas, bit for bit (microcosm#1815).

Invented supports and households only. ``atomic_geography`` drew each
household's area in a loop over the rows; it now draws each draw cell's
households together on arrays. The loop is kept unchanged in
``test_support.microcosm_build.atomic_geography_reference``, and these tests
hold the array code to it: the same areas, systems and bases on any valid
table, the same receipt from the mapping check, and a refusal wherever the
loop refused.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build import atomic_geography as geo
from test_support.microcosm_build.atomic_geography_reference import (
    reference_assign_atomic,
    reference_validate_geography,
)

_REGIONS = ("R", "S")
_PUMAS = ("A", "B", "C")
_DISTRICTS = ("01", "02", "03")
_BANDS = ("a", "b")
_CODES = ("area", "region", "puma", "district")
_WEIGHTS = ("population", "households", "band_a", "band_b")
#: The stage laws a system can declare: one stage, two, three, and a stage
#: that samples by a weight column chosen for each household.
_STAGES = (
    [{"level": "area", "weight": "population"}],
    [
        {"level": "puma", "weight": "households"},
        {"level": "area", "weight": "population"},
    ],
    [
        {"level": "district", "weight": "households"},
        {"level": "puma", "weight": "population"},
        {"level": "area", "weight": "households"},
    ],
    [
        {"level": "puma", "weight": "households"},
        {
            "level": "area",
            "weight_by": {
                "input": "band",
                "map": {"a": "band_a", "b": "band_b"},
                "default": "households",
            },
        },
    ],
    [
        {
            "level": "puma",
            "weight_by": {
                "input": "band",
                "map": {"a": "band_a", "b": "band_b"},
                "default": "population",
            },
        },
        {"level": "area", "weight": "households"},
    ],
)


def _support(data, system: str) -> geo.AtomicSupport:
    """An invented support of 3 to 20 areas with drawn codes and masses."""

    count = data.draw(st.integers(min_value=3, max_value=20))
    columns = {
        name: {
            "kind": "code",
            "source": "invented-lookup-v1",
            "vintage": "invented-2020",
            "relation": "official_tabulation" if name == "district" else "exact",
        }
        for name in _CODES
    }
    columns.update(
        {
            name: {"kind": "weight", "source": "invented-counts-v1", "basis": "units"}
            for name in _WEIGHTS
        }
    )
    arrays = {
        "area": np.asarray([f"{system[:1]}{number:03d}" for number in range(count)]),
        "region": np.asarray(
            [data.draw(st.sampled_from(_REGIONS)) for _ in range(count)]
        ),
        "puma": np.asarray([data.draw(st.sampled_from(_PUMAS)) for _ in range(count)]),
        "district": np.asarray(
            [data.draw(st.sampled_from(_DISTRICTS)) for _ in range(count)]
        ),
    }
    for name in _WEIGHTS:
        # The first area carries mass, so no weight column is all zero.
        masses = [
            data.draw(st.integers(min_value=0, max_value=6)) for _ in range(count)
        ]
        masses[0] = max(masses[0], 1)
        arrays[name] = np.asarray(masses, dtype=np.int64)
    metadata = {
        "version": 1,
        "system": system,
        "level": "block",
        "code_system": "invented",
        "vintage": "invented-2020",
        "columns": columns,
    }
    return geo.decode_atomic_support(geo.encode_atomic_support(metadata, arrays))


def _case(data):
    """Invented households, a declaration over one or two systems, and their
    supports. Some households carry an observed area; some observed values
    are missing; cells without sampling mass and observed areas that conflict
    occur, and both codes must then refuse."""

    systems = ["north"] if data.draw(st.booleans()) else ["north", "south"]
    supports = {system: _support(data, system) for system in systems}
    observes = data.draw(st.booleans())
    spec = {
        "version": 1,
        "identity": ["source_record"],
        "stream": ["sha256-u53-v1", "invented-geography", 0, 21],
        "outputs": {"area": "block", "system": "area_system", "basis": "area_basis"},
        "systems": [
            {
                "id": system,
                "level": "block",
                "code_system": "invented",
                "vintage": "invented-2020",
                "source": system + "_source",
                "selector": {"nation": [system]} if len(systems) > 1 else {},
                "constraints": [
                    {"input": "observed_region", "support": "region", "required": True},
                    {"input": "observed_puma", "support": "puma", "required": False},
                ],
                "observed_area": "observed_block" if observes else None,
                "stages": data.draw(st.sampled_from(_STAGES)),
                "layers": [],
            }
            for system in systems
        ],
    }
    count = data.draw(st.integers(min_value=1, max_value=40))
    nation = [data.draw(st.sampled_from(systems)) for _ in range(count)]
    region, puma, block = [], [], []
    for system in nation:
        arrays = supports[system].arrays
        # Mostly an area's own region and puma, so most cells have support.
        home = data.draw(st.integers(min_value=0, max_value=len(arrays["area"]) - 1))
        region.append(str(arrays["region"][home]))
        puma.append(
            data.draw(
                st.sampled_from((None, None, str(arrays["puma"][home]), _PUMAS[0]))
            )
        )
        block.append(
            data.draw(st.sampled_from((None, None, None, str(arrays["area"][home]))))
        )
    households = pd.DataFrame(
        {
            "household_id": np.arange(1, count + 1, dtype=np.int64),
            "source_record": pd.array(
                [f"source-{number}" for number in range(count)], dtype="string"
            ),
            "nation": pd.array(nation, dtype="string"),
            "observed_region": pd.array(region, dtype="string"),
            "observed_puma": pd.array(puma, dtype="string"),
            "band": pd.array(
                [data.draw(st.sampled_from((None, *_BANDS))) for _ in range(count)],
                dtype="string",
            ),
        }
    )
    if observes:
        households["observed_block"] = pd.array(block, dtype="string")
    return households, spec, supports


def _outcome(function, *arguments):
    try:
        return function(*arguments)
    except ValueError:
        return ValueError


@settings(max_examples=300, deadline=None)
@given(data=st.data())
def test_the_array_draw_gives_the_row_by_row_draws_areas(data) -> None:
    households, spec, supports = _case(data)
    before = households.copy(deep=True)
    reference = _outcome(reference_assign_atomic, households, spec, supports)
    actual = _outcome(geo.assign_atomic, households, spec, supports)
    pd.testing.assert_frame_equal(households, before)
    if reference is ValueError:
        assert actual is ValueError
        return
    assert actual is not ValueError
    pd.testing.assert_frame_equal(actual, reference)

    assigned = pd.concat([households, actual], axis=1)
    receipt = geo.validate_geography(assigned, spec, supports)
    assert receipt == reference_validate_geography(assigned, spec, supports)

    # A household keeps its area in any order and among any other households.
    order = data.draw(st.permutations(range(len(households))))
    kept = list(order[: data.draw(st.integers(min_value=1, max_value=len(order)))])
    part = geo.assign_atomic(households.iloc[kept], spec, supports)
    pd.testing.assert_frame_equal(part, actual.iloc[kept])


@settings(max_examples=150, deadline=None)
@given(data=st.data())
def test_the_array_check_refuses_what_the_row_by_row_check_refused(data) -> None:
    """One changed cell of a valid table: both checks pass it or both refuse.

    The loop failed on a missing basis with a TypeError, pandas' refusal to
    read a missing value as a truth value; the array check refuses that table
    by name, as it refuses every other."""

    households, spec, supports = _case(data)
    drawn = _outcome(geo.assign_atomic, households, spec, supports)
    if drawn is ValueError:
        return
    assigned = pd.concat([households, drawn], axis=1)
    row = data.draw(st.integers(min_value=0, max_value=len(assigned) - 1))
    column = data.draw(
        st.sampled_from(
            [
                name
                for name in (
                    "block",
                    "area_basis",
                    "observed_region",
                    "observed_puma",
                    "observed_block",
                )
                if name in assigned.columns
            ]
        )
    )
    system = str(assigned["nation"].iloc[row])
    arrays = supports[system].arrays
    value = data.draw(
        st.sampled_from(
            (
                None,
                "missing",
                "observed",
                "assigned",
                str(arrays["area"][0]),
                str(arrays["area"][-1]),
                str(arrays["region"][0]),
                _PUMAS[-1],
            )
        )
    )
    changed = assigned.copy()
    changed.iloc[row, changed.columns.get_loc(column)] = value
    try:
        reference = _outcome(reference_validate_geography, changed, spec, supports)
    except TypeError:
        reference = ValueError
    actual = _outcome(geo.validate_geography, changed, spec, supports)
    if reference is ValueError:
        assert actual is ValueError
    else:
        assert actual == reference


@settings(max_examples=400, deadline=None)
@given(
    scaled=st.lists(
        st.integers(min_value=0, max_value=2**53 - 1), min_size=1, max_size=30
    ),
    total=st.one_of(
        st.integers(min_value=1, max_value=2**31 - 1),
        st.integers(min_value=2**31, max_value=2**62),
        st.sampled_from((1, 2**31 - 1, 2**31, 2**31 + 1)),
    ),
)
def test_the_thresholds_are_the_integer_inverse_cdfs(scaled, total) -> None:
    """Every scaled uniform, at the ends of its range among them, and totals
    on both sides of the 64-bit route's limit: the integer formula, exactly."""

    values = [*scaled, 0, 2**53 - 1, 2**26 - 1, 2**26, 2**52]
    uniforms = np.asarray(values, dtype=np.float64) / float(2**53)
    assert geo._thresholds(uniforms, total).tolist() == [
        (int(u * 2**53) * total) // 2**53 for u in uniforms.tolist()
    ]


def test_a_whole_cells_picks_are_each_households_own_pick() -> None:
    columns = {
        name: {
            "kind": "code",
            "source": "invented-lookup-v1",
            "vintage": "invented-2020",
            "relation": "exact",
        }
        for name in ("area", "region")
    }
    columns["population"] = {
        "kind": "weight",
        "source": "invented-counts-v1",
        "basis": "persons",
    }
    support = geo.decode_atomic_support(
        geo.encode_atomic_support(
            {
                "version": 1,
                "system": "invented_block",
                "level": "block",
                "code_system": "invented",
                "vintage": "invented-2020",
                "columns": columns,
            },
            {
                "area": np.asarray(["0001", "0002", "0003", "0004"]),
                "region": np.asarray(["R", "R", "R", "S"]),
                "population": np.asarray([0, 2, 6, 1]),
            },
        )
    )
    index = geo._SupportIndex(support)
    stage = {"level": "area", "weight": "population"}
    cell = (("region", "R"),)
    uniforms = np.asarray([0.0, 0.25 - 1 / 2**53, 0.25, 0.5, 1 - 1 / 2**53])
    many = index.pick_many(cell, stage, uniforms)
    assert many.tolist() == [index.pick(cell, stage, float(u)) for u in uniforms]
    assert many.tolist() == ["0002", "0002", "0003", "0003", "0003"]
    assert all(type(area) is str for area in many.tolist())
    with pytest.raises(ValueError, match="zero sampling mass"):
        index.pick_many((("region", "R"), ("area", "0001")), stage, uniforms)
