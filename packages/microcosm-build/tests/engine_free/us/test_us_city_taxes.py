import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.us_city_taxes import city_inputs

RESIDENT = "pa_philadelphia_wage_tax_resident"
BASE = "pa_philadelphia_wage_tax_taxable_wages"
PAY = "employment_income_before_lsr"


@pytest.fixture
def tables():
    homes = pd.DataFrame(
        {
            "household_id": range(1, 9),
            "household_weight": range(1, 9),
            "state_fips": [8, 8, 42, 42, 10, 36, 36, 10],
            "county_fips": [b"08031", 8005, 42101, 42045, 10003, 36119, 36119, 10003],
            "place_fips": [20000, 4000, 60000, 1, 77580, 77580, 84000, 84000],
        }
    )
    people = pd.DataFrame(
        {"person_household_id": [3, 3, 4, 1, 2, 5, 6, 7, 8], PAY: [50, -5] + [5] * 7}
    )
    return homes, people


def test_boundaries_and_weights(tables):
    homes, people, audit = city_inputs(*tables)
    assert homes.index[homes.in_denver].tolist() == [0]
    assert homes.index[homes.in_wilmington].tolist() == [4]
    assert homes.index[homes.in_yonkers].tolist() == [6]
    assert people.index[people[RESIDENT]].tolist() == [0, 1]
    assert audit["cities"]["Philadelphia"] == dict(
        homes=3, people=6, earners=3, wages=150
    )


def test_wages_only_for_residents(tables):
    assert city_inputs(*tables)[1][BASE].iloc[2:].eq(0).all()


def test_negative_wage(tables):
    assert city_inputs(*tables)[1][BASE].iloc[:2].tolist() == [50, 0]


def test_blank_wage(tables):
    homes, people = tables
    people.loc[2, PAY] = np.nan
    assert city_inputs(homes, people)[1].loc[2, BASE] == 0
    people.loc[0, PAY] = np.nan
    with pytest.raises(ValueError, match="resident wage"):
        city_inputs(homes, people)


@pytest.mark.parametrize("column", ["place_fips", "county_fips"])
@pytest.mark.parametrize("absent", [True, False])
def test_unknown(tables, column, absent):
    homes, people = tables
    if absent:
        del homes[column]
    else:
        homes[column] = homes[column].astype(object)
        homes.loc[1, column] = " "
    h, p, audit = city_inputs(homes, people)
    missing = (
        {"in_wilmington", "in_yonkers"}
        if column == "place_fips"
        else {"in_denver", RESIDENT, BASE}
    )
    assert missing.isdisjoint(set(h) | set(p))
    assert len(h.columns) + len(p.columns) == 5 - len(missing)
    assert audit["unavailable"] == {
        key: {"missing": column, "homes": 8 if absent else 1} for key in missing
    }


@pytest.mark.parametrize("empty", ["", b""])
def test_home_in_no_place(tables, empty):
    homes, people = tables
    homes["block_geoid"] = [
        f"{int(county):05d}0000000001" for county in homes.county_fips
    ]
    homes["place_fips"] = homes.place_fips.astype(object)
    homes.loc[1, "place_fips"] = empty
    h, _, audit = city_inputs(homes, people)
    assert not audit["unavailable"]
    assert h.index[h.in_wilmington].tolist() == [4]
    assert h.index[h.in_yonkers].tolist() == [6]
    # Without its block, or when the code is missing, the place is unknown.
    for column, value in (("block_geoid", None), ("place_fips", np.nan)):
        changed = homes.copy()
        changed.loc[1, column] = value
        unavailable = city_inputs(changed, people)[2]["unavailable"]
        assert set(unavailable) == {"in_wilmington", "in_yonkers"}


def test_unknown_state(tables):
    homes, people = tables
    homes["state_fips"] = homes["state_fips"].astype("Int64")
    homes.loc[2, "state_fips"] = pd.NA
    h, p, audit = city_inputs(homes, people)
    assert h.empty and p.empty and not audit["cities"]
    assert {item["missing"] for item in audit["unavailable"].values()} == {"state_fips"}


@pytest.mark.parametrize("dtype", ["category", "string", object])
@pytest.mark.parametrize("missing", [False, True])
def test_stored_types(tables, dtype, missing):
    homes, people = tables
    expected = city_inputs(homes, people)[0]
    text = homes["place_fips"].map("{:05d}".format).astype(object)
    if missing:
        text[0] = pd.NA
    homes["place_fips"] = text.astype(dtype)
    h, _, audit = city_inputs(homes, people)
    if missing:
        assert set(audit["unavailable"]) == {"in_wilmington", "in_yonkers"}
    else:
        pd.testing.assert_frame_equal(h, expected)


@pytest.mark.parametrize("code", [84000, "84000"])
def test_one_category(tables, code):
    """pandas keeps a mapped column categorical only if its codes stay distinct."""
    homes, people = tables
    homes["place_fips"] = 84000
    expected = city_inputs(homes, people)[0]
    assert expected.in_yonkers.sum() == 2
    homes["place_fips"] = pd.Categorical([code] * len(homes))
    h, _, audit = city_inputs(homes, people)
    assert not audit["unavailable"]
    pd.testing.assert_frame_equal(h, expected)


@pytest.mark.parametrize("code", ["084000", "84e3", "8400", "84000.0", " 84000"])
def test_malformed_code(tables, code):
    homes, people = tables
    homes["place_fips"] = homes["place_fips"].map("{:05d}".format).astype(object)
    homes.loc[6, "place_fips"] = code
    with pytest.raises(ValueError, match="Invalid place_fips"):
        city_inputs(homes, people)


def test_block(tables):
    homes, people = tables
    homes.loc[0, "block_geoid"] = "080050000000001"
    with pytest.raises(ValueError, match="block_geoid"):
        city_inputs(homes, people)


@pytest.mark.parametrize("column", ["in_wilmington", RESIDENT, BASE])
def test_existing(tables, column):
    homes, people = tables
    h, p, audit = city_inputs(*tables)
    target, values = (homes, h) if column in h else (people, p)
    target[column] = values[column]
    assert city_inputs(*tables)[2] == audit
    target.loc[0, column] = 1 if column == BASE else not target.loc[0, column]
    with pytest.raises(ValueError, match=column):
        city_inputs(*tables)


def test_order(tables):
    homes, people = tables
    h, p, audit = city_inputs(*tables)
    shuffled = city_inputs(homes.iloc[::-1], people.sample(frac=1, random_state=52))
    for expected, actual in zip((h, p), shuffled[:2], strict=True):
        pd.testing.assert_frame_equal(expected, actual.sort_index())
    assert shuffled[2] == audit


def test_no_residents(tables):
    homes, people = tables
    h, p, audit = city_inputs(
        homes.iloc[1::2], people[people.person_household_id % 2 == 0]
    )
    assert not h.any().any() and not p.any().any()
    assert all(city["homes"] == 0 for city in audit["cities"].values())


def test_limits(tables):
    scope = city_inputs(*tables)[2]["scope"]
    for phrase in (
        "Resident estimates only",
        "nonresidents working in Philadelphia, Wilmington or Yonkers",
        "Wilmington and Yonkers nonresident earnings",
        "Philadelphia's reduced rate",
        "Denver's occupational tax",
    ):
        assert phrase in scope
