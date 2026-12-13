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

    # Connecticut 2022 planning region FIPS uses exact tract membership (09110 Capitol)
    ct = resolve("us", {"county_fips": "09110"})
    assert ct.attributes["state_code"] == "CT"
    assert ct.aliases_applied == {
        "county_fips": f"09110->{ct.attributes['county_fips']}"
    }
    # Coventry (ZIP 06238, Tolland County) belongs to Capitol planning region (09110)
    ct_cov = resolve("us", {"county_fips": "09110", "zip_code": "06238"})
    assert ct_cov.attributes["zcta"] == "06238"
    assert ct_cov.attributes["county_fips"] == "09013"
    assert ct_cov.vintages["block"] == "2020_tabulation_blocks"
    assert "zcta" in ct_cov.vintages

    # Dallas ZIP 75201 -> Dallas County TX (48113)
    tx = resolve("us", {"zip_code": "75201"})
    assert tx.attributes["state_code"] == "TX"
    assert tx.attributes["county_fips"] == "48113"
    assert tx.attributes["zcta"] == "75201"
    assert len(tx.attributes["school_district"]) == 7

    # NYC place condition == in_nyc flag; supplied_fields cleans flag prefix
    nyc_flag = resolve("us", {"in_nyc": True})
    nyc_place = resolve("us", {"state_code": "NY", "place_fips": "51000"})
    assert nyc_flag.anchor == nyc_place.anchor
    assert nyc_flag.attributes["in_nyc"] is True
    assert nyc_flag.attributes["place_fips"] == "51000"
    assert "in_nyc" in nyc_flag.supplied_fields
    assert "in_nyc" not in nyc_flag.inferred_fields

    # String "false" boolean flag must NOT evaluate to True
    not_nyc = resolve("us", {"state_code": "NY", "in_nyc": "false"})
    assert not_nyc.attributes["in_nyc"] is False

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
        {"state_code": "GU", "block_geoid": "100010401003015"},
        {"state_code": "GU", "zip_code": "10001"},
        {"state_code": "GU", "in_nyc": True},
        {"zip_code": "00000"},
        {"zcta": "00000"},
        {"three_digit_zip_code": "000"},
        {"unknown_geo_field": "foo"},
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


def test_unicode_digits_rejected_and_ct_town_fmr_areas():
    from microcosm.geo.countries.us import ct_hud_fmr_area_for_block

    with pytest.raises(GeographyConflictError):
        resolve("us", {"zip_code": "¹0001"})
    with pytest.raises(GeographyConflictError):
        resolve("us", {"block_geoid": "¹60014001001009"})
    assert ct_hud_fmr_area_for_block("090093461011001") == "0914058300"
    assert ct_hud_fmr_area_for_block("090138501001000") == "0911017800"


def test_post_2020_usps_zip_falls_back_to_scf_while_rejecting_conflicts_and_sentinels():
    # USPS assigned 97129 to Hillsboro, OR (Washington County 41067) effective July 2026.
    res = resolve(
        "us",
        {"state_name": "OR", "county_fips": "41067", "zip_code": "97129"},
    )
    assert res.attributes["state_code"] == "OR"
    assert res.attributes["county_fips"] == "41067"
    assert res.attributes["zip_code"] == "97129"
    assert res.attributes["three_digit_zip_code"] == "971"
    assert res.aliases_applied.get("zip_code_scf_fallback") == "97129->971"

    # HUD SAFMR non-ZCTA ZIP 66036 (KS) preserves supplied zip_code="66036" while anchoring in KS 660xx.
    ks = resolve("us", {"state_code": "KS", "zip_code": "66036"})
    assert ks.attributes["state_code"] == "KS"
    assert ks.attributes["zip_code"] == "66036"
    assert ks.attributes["zcta"] != "66036"
    assert "zcta" in ks.inferred_fields

    # Unpopulated-only 2020 ZCTA (89437) anchors in Storey County, NV (not CA)
    nv_89437 = resolve("us", {"zip_code": "89437"})
    assert nv_89437.attributes["state_code"] == "NV"
    assert nv_89437.attributes["county_fips"] == "32029"
    assert nv_89437.attributes["zip_code"] == "89437"

    # Multi-state SCF 840 (NV + UT): post-2020 Lehi UT ZIP 84048 requires jurisdiction evidence
    ut_84048 = resolve("us", {"state_code": "UT", "zip_code": "84048"})
    assert ut_84048.attributes["state_code"] == "UT"
    assert ut_84048.attributes["zip_code"] == "84048"

    # Wrong state for 971xx SCF or unpopulated 89437 still conflicts, ambiguous multi-state
    # non-ZCTA 84048 alone raises, strict zcta rejects non-2020 ZCTA, and unassigned 99999 raises.
    for bad in (
        {"state_name": "CA", "zip_code": "97129"},
        {"state_code": "CA", "zip_code": "89437"},
        {"zip_code": "84048"},
        {"state_name": "OR", "county_fips": "41067", "zcta": "97129"},
        {"zip_code": "99999"},
    ):
        with pytest.raises(GeographyConflictError):
            resolve("us", bad)


def test_outlying_territory_zip_validation_and_passthrough():
    gu = resolve("us", {"state_code": "GU", "zip_code": "96910"})
    assert gu.is_passthrough
    assert gu.anchor == ""
    assert gu.attributes["state_code"] == "GU"
    assert gu.attributes["state_fips"] == 66
    assert gu.attributes["county_fips"] == "66010"
    assert gu.attributes["zip_code"] == "96910"
    assert gu.attributes["three_digit_zip_code"] == "969"

    vi = resolve("us", {"state_code": "VI", "zip_code": "00802"})
    assert vi.is_passthrough
    assert vi.attributes["state_code"] == "VI"
    assert vi.attributes["county_fips"] == "78030"
    assert vi.attributes["zip_code"] == "00802"
    assert vi.attributes["three_digit_zip_code"] == "008"

    mp = resolve("us", {"zip_code": "96950"})
    assert mp.is_passthrough
    assert mp.attributes["state_code"] == "MP"
    assert mp.attributes["county_fips"] == "69110"
    assert mp.attributes["zip_code"] == "96950"

    for bad in (
        {"state_code": "GU", "zip_code": "10001"},
        {"state_code": "GU", "zip_code": "96950"},
        {"state_code": "CA", "zip_code": "96910"},
        {"state_code": "GU", "three_digit_zip_code": "008"},
        {"county_fips": "78010", "zip_code": "00802"},  # St. Croix vs St. Thomas
        {"county_fips": "69100", "zip_code": "96950"},  # Rota vs Saipan
    ):
        with pytest.raises(GeographyConflictError):
            resolve("us", bad)


def test_round29_unpopulated_zcta_and_multistate_prefix_guards():
    # Unpopulated 89437 belongs exclusively to Storey County (32029), NV — reject Churchill (32001)
    with pytest.raises(GeographyConflictError):
        resolve("us", {"zip_code": "89437", "block_geoid": "320019501001029"})

    # Unpopulated 32899 (Kennedy Space Center) belongs to Brevard County (12009), FL — never widen to Orange (12095)
    fl_32899 = resolve("us", {"zip_code": "32899"})
    assert fl_32899.attributes["state_code"] == "FL"
    assert fl_32899.attributes["county_fips"] == "12009"
    assert fl_32899.attributes["zip_code"] == "32899"
    fl_32899_brevard = resolve("us", {"zip_code": "32899", "county_fips": "12009"})
    assert fl_32899_brevard.anchor == fl_32899.anchor
    fl_32899_block = resolve(
        "us", {"zip_code": "32899", "block_geoid": fl_32899.anchor}
    )
    assert fl_32899_block.anchor == fl_32899.anchor
    # Round-30: Resubmitting 32899 with its own returned 3-digit prefix 328 succeeds
    # (with or without block_geoid), while a mismatched prefix 327 raises.
    fl_32899_zip3 = resolve("us", {"zip_code": "32899", "three_digit_zip_code": "328"})
    assert fl_32899_zip3.anchor == fl_32899.anchor
    assert fl_32899_zip3.attributes["three_digit_zip_code"] == "328"
    fl_32899_zip3_blk = resolve(
        "us",
        {
            "zip_code": "32899",
            "three_digit_zip_code": "328",
            "block_geoid": fl_32899.anchor,
        },
    )
    assert fl_32899_zip3_blk.anchor == fl_32899.anchor
    for bad_32899 in (
        {"zip_code": "32899", "three_digit_zip_code": "327"},
        {
            "zip_code": "32899",
            "three_digit_zip_code": "327",
            "block_geoid": fl_32899.anchor,
        },
        {"zip_code": "32899", "county_fips": "12095"},
    ):
        with pytest.raises(GeographyConflictError):
            resolve("us", bad_32899)

    # Multi-state 3-digit prefix 840 alone is ambiguous; CBSA 39340 disambiguates 84048 to Utah
    with pytest.raises(GeographyConflictError):
        resolve("us", {"three_digit_zip_code": "840"})
    ut_cbsa = resolve("us", {"zip_code": "84048", "cbsa_code": "39340"})
    assert ut_cbsa.attributes["state_code"] == "UT"
    assert ut_cbsa.attributes["zip_code"] == "84048"
    assert ut_cbsa.attributes["cbsa_code"] == "39340"
    ut_scf_cbsa = resolve("us", {"three_digit_zip_code": "840", "cbsa_code": "39340"})
    assert ut_scf_cbsa.attributes["state_code"] == "UT"

    # Round-31: Populated cross-state ZCTA (02861) paired with its own 3-digit prefix 028 succeeds
    ri_ma_02861 = resolve("us", {"zip_code": "02861"})
    ri_ma_02861_both = resolve(
        "us", {"zip_code": "02861", "three_digit_zip_code": "028"}
    )
    assert ri_ma_02861_both.anchor == ri_ma_02861.anchor
    assert ri_ma_02861_both.attributes["three_digit_zip_code"] == "028"
    with pytest.raises(GeographyConflictError):
        resolve("us", {"zip_code": "02861", "three_digit_zip_code": "029"})


def test_us_palau_and_armed_forces_passthrough():
    # Palau (PW, official FIPS 70)
    pw = resolve("us", {"state_code": "PW"})
    assert pw.is_passthrough is True
    assert pw.anchor == ""
    assert pw.attributes["state_fips"] == 70
    assert pw.attributes["state_code"] == "PW"
    pw_name = resolve("us", {"state_name": "Palau", "zip_code": "96940"})
    assert pw_name.is_passthrough is True
    assert pw_name.attributes["state_fips"] == 70
    assert pw_name.attributes["zip_code"] == "96940"
    with pytest.raises(GeographyConflictError):
        resolve("us", {"state_code": "PW", "zip_code": "10001"})

    # Armed Forces postal codes (AA, AE, AP)
    for code, full_name, sample_zip in (
        ("AA", "Armed Forces Americas (Except Canada)", "34002"),
        ("AE", "Armed Forces Africa/Canada/Europe/Middle East", "09001"),
        ("AP", "Armed Forces Pacific", "96205"),
    ):
        res = resolve("us", {"state_code": code})
        assert res.is_passthrough is True
        assert res.anchor == ""
        assert res.attributes["state_fips"] == 0
        assert res.attributes["state_code"] == code
        res_name = resolve("us", {"state_name": full_name, "zip_code": sample_zip})
        assert res_name.is_passthrough is True
        assert res_name.attributes["state_code"] == code
        assert res_name.attributes["zip_code"] == sample_zip
        assert res_name.attributes["three_digit_zip_code"] == sample_zip[:3]
        res_zip = resolve("us", {"zip_code": sample_zip})
        assert res_zip.is_passthrough is True
        assert res_zip.attributes["state_code"] == code
        res_with_zero_fips = resolve("us", {"state_fips": 0, "state_code_str": code})
        assert res_with_zero_fips.is_passthrough is True
        assert res_with_zero_fips.attributes["state_code"] == code
        assert res_with_zero_fips.attributes["state_fips"] == 0

    for bad in (
        {"state_fips": 0},
        {"state_fips": 0, "state_code": "NY"},
        {"state_code": "AE", "state_fips": 36},
        {"state_code": "AE", "zip_code": "10001"},
        {"state_code": "AE", "zip_code": "96205"},
        {"state_code": "AE", "in_nyc": True},
        {"state_code": "AA", "state_code_str": "AP"},
    ):
        with pytest.raises(GeographyConflictError):
            resolve("us", bad)


def test_unpopulated_zip_block_and_tract_monotonicity():
    """Round 39 #1: narrowing tract+unpopulated ZIP with an exact block stays rejected."""
    with pytest.raises(GeographyConflictError):
        resolve("us", {"zip_code": "35249", "tract_geoid": "01073010001"})
    with pytest.raises(GeographyConflictError):
        resolve(
            "us",
            {
                "zip_code": "35249",
                "tract_geoid": "01073010001",
                "block_geoid": "010730100011000",
            },
        )
    with pytest.raises(GeographyConflictError):
        resolve("us", {"zip_code": "35249", "block_geoid": "010730100011000"})


def test_military_and_usvi_zip3_only_passthrough():
    """Round 41 #1: exclusive military (090) and USVI (008) 3-digit ZIP prefixes resolve cleanly."""
    res_ae = resolve("us", {"three_digit_zip_code": "090"})
    assert res_ae.is_passthrough is True
    assert res_ae.attributes["state_code"] == "AE"
    assert res_ae.attributes["state_fips"] == 0
    assert res_ae.attributes["three_digit_zip_code"] == "090"

    res_vi = resolve("us", {"three_digit_zip_code": "008"})
    assert res_vi.is_passthrough is True
    assert res_vi.attributes["state_code"] == "VI"
    assert res_vi.attributes["state_fips"] == 78
    assert res_vi.attributes["three_digit_zip_code"] == "008"

    # Round 52 #1: resubmitting resolved state_fips=0 alongside military ZIP / ZIP3 succeeds.
    res_ae_rt = resolve("us", {"three_digit_zip_code": "090", "state_fips": 0})
    assert res_ae_rt.is_passthrough is True
    assert res_ae_rt.attributes["state_code"] == "AE"
    assert res_ae_rt.attributes["state_fips"] == 0

    res_zip_rt = resolve("us", {"zip_code": "09012-1234", "state_fips": 0})
    assert res_zip_rt.is_passthrough is True
    assert res_zip_rt.attributes["state_code"] == "AE"
    assert res_zip_rt.attributes["state_fips"] == 0


def test_us_materializes_all_declared_derived_flags():
    denver = resolve("us", {"in_denver": True})
    assert denver.attributes["county_fips"] == "08031"
    assert denver.attributes["in_denver"] is True
    assert denver.attributes["in_co"] is True
    assert denver.attributes["in_nyc"] is False

    # County flag in_la (06037) takes precedence over Louisiana state code (22).
    la_county = resolve("us", {"in_la": True})
    assert la_county.attributes["county_fips"] == "06037"
    assert la_county.attributes["in_la"] is True
    assert la_county.attributes["in_ca"] is True

    orleans = resolve("us", {"county_fips": "22071"})
    assert orleans.attributes["in_la"] is False


def _fields(constraints) -> tuple[str, ...]:
    with pytest.raises(GeographyConflictError) as caught:
        resolve("us", constraints)
    return caught.value.fields


@pytest.mark.parametrize(
    ("bad", "fields"),
    [
        # Unknown or malformed codes name the one input.
        ({"state_code": "ZZ"}, ("state_code",)),
        ({"state_fips": 0}, ("state_fips",)),
        ({"county": "NOWHERE_COUNTY_ZZ"}, ("county",)),
        ({"county_fips": "99999"}, ("county_fips",)),
        ({"block_geoid": "100010401003015"}, ("block_geoid",)),
        ({"block_geoid": "12345"}, ("block_geoid",)),
        ({"zip_code": "00000"}, ("zip_code",)),
        ({"zip_code": "¹0001"}, ("zip_code",)),
        ({"in_nyc": 2}, ("in_nyc",)),
        ({"unknown_geo_field": "foo"}, ("unknown_geo_field",)),
        ({"three_digit_zip_code": "840"}, ("three_digit_zip_code",)),
        # Two incompatible inputs name both, under the caller's own keys.
        ({"state_code": "CA", "zip_code": "10001"}, ("state_code", "zip_code")),
        (
            {"state_name": "Texas", "county_fips": "53033"},
            ("county_fips", "state_name"),
        ),
        ({"state_code": "NY", "place_fips": "0651000"}, ("place_fips", "state_code")),
        ({"state_code": "TX", "in_nyc": True}, ("in_nyc", "state_code")),
        (
            {"block_geoid": "240317012011000", "state_code": "VA"},
            ("block_geoid", "state_code"),
        ),
        (
            {"county_str": "Alameda County, CA", "zip_code": "10001"},
            ("county_str", "zip_code"),
        ),
        (
            {"zip_code": "32899", "three_digit_zip_code": "327"},
            ("three_digit_zip_code", "zip_code"),
        ),
        # Armed Forces and outlying-territory passthroughs.
        ({"state_code": "AE", "state_fips": 36}, ("state_code", "state_fips")),
        ({"state_code": "AE", "zip_code": "10001"}, ("state_code", "zip_code")),
        (
            {"state_code": "AA", "state_code_str": "AP"},
            ("state_code", "state_code_str"),
        ),
        ({"state_code": "GU", "zip_code": "10001"}, ("state_code", "zip_code")),
        ({"state_code": "GU", "in_nyc": True}, ("in_nyc", "state_code")),
        ({"county_fips": "78010", "zip_code": "00802"}, ("county_fips", "zip_code")),
        (
            {"state_code": "GU", "three_digit_zip_code": "008"},
            ("state_code", "three_digit_zip_code"),
        ),
    ],
)
def test_us_conflicts_name_the_inputs_in_conflict(bad, fields):
    assert _fields(bad) == fields


def test_us_three_way_empty_intersection_names_all_three_inputs():
    # Jefferson County AL, ZCTA 35022 and district AL-06 meet pairwise, but no
    # populated block lies in all three.
    triple = {
        "county_fips": "01073",
        "zcta": "35022",
        "congressional_district_geoid": 106,
    }
    for left, right in (
        ("county_fips", "zcta"),
        ("county_fips", "congressional_district_geoid"),
        ("zcta", "congressional_district_geoid"),
    ):
        resolve("us", {left: triple[left], right: triple[right]})
    assert _fields(triple) == ("congressional_district_geoid", "county_fips", "zcta")


def test_us_fields_leave_the_message_unchanged():
    with pytest.raises(GeographyConflictError) as caught:
        resolve("us", {"state_code": "CA", "zip_code": "10001"})
    assert str(caught.value) == (
        "Incompatible or unknown geographic inputs {'state_code': 'CA', "
        "'zip_code': '10001'}: No populated block_geoid matches constraints: "
        "[state_fips=6, zip_code=10001]."
    )
