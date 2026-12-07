"""Tests for the US 2020 Census block resolver inside microcosm-geo."""

from __future__ import annotations

import pytest

from microcosm.geo import GeographyConflictError, lookup, resolve


def test_us_coarse_and_exact_resolution():
    res = resolve("us", {"state_code": "CA"})
    assert res.country == "us"
    assert res.anchor_name == "block_geoid"
    assert res.anchor.startswith("06001")
    assert res.attributes["state_fips"] == 6
    assert res.attributes["state_code"] == "CA"
    assert res.attributes["county_fips"] == "06001"
    assert res.attributes["zcta"]

    # Dallas ZIP 75201 -> Dallas County TX (48113)
    tx = resolve("us", {"zip_code": "75201"})
    assert tx.attributes["state_code"] == "TX"
    assert tx.attributes["county_fips"] == "48113"
    assert tx.attributes["zcta"] == "75201"
    assert len(tx.attributes["school_district"]) == 7

    # NYC place condition == in_nyc flag
    nyc_flag = resolve("us", {"in_nyc": True})
    nyc_place = resolve("us", {"state_code": "NY", "place_fips": "51000"})
    assert nyc_flag.anchor == nyc_place.anchor
    assert nyc_flag.attributes["in_nyc"] is True
    assert nyc_flag.attributes["place_fips"] == "51000"

    # ZIP+4 normalization
    zip4 = resolve("us", {"zip_code": "90019-1234"})
    assert zip4.attributes["zcta"] == "90019"
    assert zip4.attributes["county_fips"] == "06037"

    # Puerto Rico is in the 2020 block spine
    pr = resolve("us", {"state_code": "PR"})
    assert pr.anchor.startswith("72")
    assert pr.is_passthrough is False

    # Outlying territory passthrough
    gu = resolve("us", {"state_code": "GU"})
    assert gu.is_passthrough is True
    assert gu.anchor == ""
    assert gu.attributes["state_fips"] == 66
    assert gu.attributes["county_fips"] == ""


@pytest.mark.parametrize(
    "bad",
    [
        {"state_code": "CA", "zip_code": "10001"},
        {"state_code": "TX", "county_fips": "53033"},
        {"state_code": "NY", "place_fips": "0651000"},
        {"state_code": "TX", "in_nyc": True},
        {"county_fips": "99999"},
        {"block_geoid": "361190001001000"},
    ],
)
def test_us_conflicts_raise(bad):
    with pytest.raises(GeographyConflictError):
        resolve("us", bad)


def test_us_vectorized_lookup():
    attrs = lookup("us", ["240317012011000", "360811551032000", "481130005021008", ""])
    assert attrs.matched.tolist() == [True, True, True, False]
    assert attrs.zcta.tolist() == ["20852", "11004", "75201", ""]
    assert attrs.school_district.tolist() == ["2400480", "3620580", "4816230", ""]
