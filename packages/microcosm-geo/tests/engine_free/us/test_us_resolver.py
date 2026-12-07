"""Tests for the US 2020 Census block resolver inside microcosm-geo."""

from __future__ import annotations

import numpy as np
import pytest

from microcosm.geo import GeographyConflictError, lookup, resolve
from microcosm.geo.countries.us import load_us_spine


def test_us_spine_exact_block_membership_no_rle_gaps():
    spine = load_us_spine()
    assert spine.start_anchor is not None and spine.end_anchor is not None
    admitted = int(np.sum((spine.end_anchor - spine.start_anchor) + 1))
    assert admitted == 8_174_955
    assert len(spine.sha256) == 64

    # Block 100010401003015 does not exist in Delaware's 2020 Census blocks
    # and must NOT be admitted via RLE gap merging.
    assert spine.find_anchor_index("100010401003015") is None
    with pytest.raises(GeographyConflictError):
        resolve("us", {"block_geoid": "100010401003015"})
    assert lookup("us", ["100010401003015"]).matched.tolist() == [False]


def test_us_coarse_and_exact_resolution():
    res = resolve("us", {"state_code": "CA"})
    assert res.country == "us"
    assert res.anchor_name == "block_geoid"
    assert res.anchor.startswith("06001")
    assert res.attributes["state_fips"] == 6
    assert res.attributes["state_code"] == "CA"
    assert res.attributes["county_fips"] == "06001"
    assert res.attributes["zcta"]
    assert "state_fips" in res.supplied_fields
    assert "county_fips" in res.inferred_fields
    assert len(res.spine_sha256) == 64

    # Standalone county enum & display names resolve without external callback
    ala_enum = resolve("us", {"county": "ALAMEDA_COUNTY_CA"})
    ala_disp = resolve("us", {"county_str": "Alameda County, CA"})
    assert ala_enum.anchor == ala_disp.anchor
    assert ala_enum.attributes["county_fips"] == "06001"

    # Connecticut 2022 planning region FIPS -> legacy 2020 county with alias provenance
    ct = resolve("us", {"county_fips": "09110"})
    assert ct.attributes["state_code"] == "CT"
    assert ct.attributes["county_fips"] == "09003"
    assert ct.aliases_applied == {"county_fips": "09110->09003"}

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
        {"block_geoid": "100010401003015"},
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
