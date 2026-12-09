"""Tests for the UK Output Area resolver inside microcosm-geo."""

from __future__ import annotations

import pytest

from microcosm.geo import GeographyConflictError, lookup, resolve
from microcosm.geo.countries.uk import load_uk_spine


def test_uk_coarse_and_exact_resolution_across_all_four_nations():
    spine = load_uk_spine()
    # OGL v3.0 clean: postcode_district / Royal Mail PAF intentionally excluded.
    assert "postcode_district" not in spine.cat_columns
    assert len(spine.sha256) == 64

    # Default unconstrained household resolves cleanly inside London (not Maidstone!)
    default_uk = resolve("uk", {})
    assert default_uk.country == "uk"
    assert default_uk.anchor_name == "oa_code"
    assert default_uk.attributes["region"] == "LONDON"
    assert default_uk.attributes["country"] == "ENGLAND"
    assert default_uk.supplied_fields == ()
    assert "brma" in default_uk.inferred_fields
    assert default_uk.attributes["brma"] in {
        "CENTRAL_LONDON",
        "INNER_EAST_LONDON",
        "INNER_NORTH_LONDON",
        "INNER_SOUTH_EAST_LONDON",
        "INNER_SOUTH_WEST_LONDON",
        "INNER_WEST_LONDON",
        "NORTH_WEST_LONDON",
        "OUTER_EAST_LONDON",
        "OUTER_NORTH_EAST_LONDON",
        "OUTER_NORTH_LONDON",
        "OUTER_SOUTH_EAST_LONDON",
        "OUTER_SOUTH_LONDON",
        "OUTER_SOUTH_WEST_LONDON",
        "OUTER_WEST_LONDON",
    }

    # Westminster -> Central London
    westminster = resolve("uk", {"local_authority": "WESTMINSTER"})
    assert westminster.attributes["region"] == "LONDON"
    assert westminster.attributes["local_authority"] == "WESTMINSTER"
    assert westminster.attributes["brma"] == "CENTRAL_LONDON"
    assert "local_authority" in westminster.supplied_fields
    assert "brma" in westminster.inferred_fields

    # Abolished pre-2023 English local authorities match ONLY their exact 2022 OAs
    carlisle = resolve("uk", {"local_authority": "CARLISLE"})
    assert carlisle.attributes["local_authority"] == "CUMBERLAND"
    assert carlisle.attributes["region"] == "NORTH_WEST"
    assert carlisle.aliases_applied == {"local_authority": "CARLISLE->CUMBERLAND"}
    carlisle_by_code = resolve("uk", {"local_authority_code": "E07000028"})
    assert carlisle_by_code.anchor == carlisle.anchor
    assert carlisle_by_code.aliases_applied == {
        "local_authority_code": "E07000028->E06000063"
    }
    carlisle_attrs = lookup("uk", [carlisle.anchor])
    assert carlisle_attrs.legacy_local_authority.tolist() == ["CARLISLE"]
    assert carlisle_attrs.legacy_local_authority_code.tolist() == ["E07000028"]
    allerdale = resolve("uk", {"local_authority": "ALLERDALE"})
    assert allerdale.anchor != carlisle.anchor

    harrogate = resolve("uk", {"local_authority": "HARROGATE"})
    assert harrogate.attributes["local_authority"] == "NORTH_YORKSHIRE"
    assert harrogate.aliases_applied == {
        "local_authority": "HARROGATE->NORTH_YORKSHIRE"
    }

    # NI multi-BRMA LGD overlaps via 100% OGL v3.0 SDZ2021 / DEA2014 mapping
    for brma in (
        "BELFAST",
        "SOUTH_EAST_NI",
        "LOUGH_NEAGH_LOWER",
        "LOUGH_NEAGH_UPPER",
    ):
        lisburn_pair = resolve(
            "uk", {"local_authority": "LISBURN_AND_CASTLEREAGH", "brma": brma}
        )
        assert lisburn_pair.anchor.startswith("N")
        assert lisburn_pair.attributes["local_authority"] == "LISBURN_AND_CASTLEREAGH"
        assert lisburn_pair.attributes["brma"] == brma

    for brma in ("NORTH_WEST_NI", "SOUTH_WEST_NI"):
        derry_pair = resolve(
            "uk", {"local_authority": "DERRY_CITY_AND_STRABANE", "brma": brma}
        )
        assert derry_pair.anchor.startswith("N")
        assert derry_pair.attributes["local_authority"] == "DERRY_CITY_AND_STRABANE"
        assert derry_pair.attributes["brma"] == brma

    for brma in (
        "LOUGH_NEAGH_LOWER",
        "LOUGH_NEAGH_UPPER",
        "SOUTH_NI",
        "SOUTH_WEST_NI",
    ):
        mid_ulster = resolve("uk", {"local_authority": "MID_ULSTER", "brma": brma})
        assert mid_ulster.anchor.startswith("N")
        assert mid_ulster.attributes["local_authority"] == "MID_ULSTER"
        assert mid_ulster.attributes["brma"] == brma

    for brma in ("NORTH_NI", "NORTH_WEST_NI", "LOUGH_NEAGH_UPPER"):
        causeway = resolve(
            "uk", {"local_authority": "CAUSEWAY_COAST_AND_GLENS", "brma": brma}
        )
        assert causeway.anchor.startswith("N")
        assert causeway.attributes["local_authority"] == "CAUSEWAY_COAST_AND_GLENS"
        assert causeway.attributes["brma"] == brma

    for brma in ("BELFAST", "SOUTH_EAST_NI", "LOUGH_NEAGH_UPPER"):
        belfast_pair = resolve("uk", {"local_authority": "BELFAST", "brma": brma})
        assert belfast_pair.anchor.startswith("N")
        assert belfast_pair.attributes["local_authority"] == "BELFAST"
        assert belfast_pair.attributes["brma"] == brma

    # Pre-April-2021 Northamptonshire authorities (Corby E07000150)
    corby = resolve("uk", {"local_authority": "CORBY"})
    corby_code = resolve("uk", {"local_authority_code": "E07000150"})
    assert corby.anchor == corby_code.anchor
    assert corby.attributes["local_authority"] == "NORTH_NORTHAMPTONSHIRE"
    corby_attrs = lookup("uk", [corby.anchor])
    assert corby_attrs.legacy_local_authority.tolist() == ["CORBY"]
    assert corby_attrs.legacy_local_authority_code.tolist() == ["E07000150"]

    # Lowercase OA codes match cleanly in lookup()
    lower_attrs = lookup("uk", ["s00135307"])
    assert lower_attrs.matched.tolist() == [True]
    assert lower_attrs.country.tolist() == ["SCOTLAND"]

    # Scotland
    edinburgh = resolve("uk", {"local_authority": "CITY_OF_EDINBURGH"})
    assert edinburgh.anchor.startswith("S")
    assert edinburgh.attributes["country"] == "SCOTLAND"
    assert edinburgh.attributes["region"] == "SCOTLAND"
    assert edinburgh.attributes["brma"] == "LOTHIAN"

    # Wales
    cardiff = resolve("uk", {"local_authority": "CARDIFF"})
    assert cardiff.anchor.startswith("W")
    assert cardiff.attributes["country"] == "WALES"
    assert cardiff.attributes["region"] == "WALES"
    assert cardiff.attributes["brma"] == "CARDIFF"

    # Northern Ireland
    belfast = resolve("uk", {"local_authority": "BELFAST"})
    assert belfast.anchor.startswith("N")
    assert belfast.attributes["country"] == "NORTHERN_IRELAND"
    assert belfast.attributes["region"] == "NORTHERN_IRELAND"
    assert belfast.attributes["brma"] == "BELFAST"

    # Exact OA lookup round-trips identically and rejects overlong malformed codes
    attrs = lookup(
        "uk",
        [
            westminster.anchor,
            edinburgh.anchor,
            cardiff.anchor,
            belfast.anchor,
            f"{westminster.anchor}typo",
            "",
        ],
    )
    assert attrs.matched.tolist() == [True, True, True, True, False, False]
    assert attrs.country.tolist() == [
        "ENGLAND",
        "SCOTLAND",
        "WALES",
        "NORTHERN_IRELAND",
        "",
        "",
    ]
    assert attrs.brma.tolist() == [
        "CENTRAL_LONDON",
        "LOTHIAN",
        "CARDIFF",
        "BELFAST",
        "",
        "",
    ]


@pytest.mark.parametrize(
    "bad",
    [
        {"region": "LONDON", "brma": "MAIDSTONE"},
        {"country": "SCOTLAND", "local_authority": "WESTMINSTER"},
        {"region": "WALES", "local_authority": "CITY_OF_EDINBURGH"},
        {"country": "NORTHERN_IRELAND", "brma": "CENTRAL_LONDON"},
        {"oa_code": "E99999999"},
        {"oa_code": "E00000001typo"},
        {"region": "ATLANTIS"},
        {"postcode": "AL2 1BB"},
    ],
)
def test_uk_conflicts_raise(bad):
    with pytest.raises(GeographyConflictError):
        resolve("uk", bad)


def test_uk_glengormley_newtownabbey_maps_to_lough_neagh_upper():
    # Packaged UK spine is 100% OGL v3.0 (no restricted LPS NI postcode splits).
    spine = load_uk_spine()
    assert spine.metadata.get("split_oa_brmas") == {}

    # Antrim and Newtownabbey (N09000001, e.g. N20000237) maps to LOUGH_NEAGH_UPPER
    # under the OGL NISRA LGD/DEA/SDZ mapping; Belfast LGD (N20000795) maps to BELFAST.
    res_an = resolve("uk", {"oa_code": "N20000237"})
    assert res_an.anchor == "N20000237"
    assert lookup("uk", ["N20000237"]).brma[0] == "LOUGH_NEAGH_UPPER"
    assert (
        resolve("uk", {"oa_code": "N20000237", "brma": "LOUGH_NEAGH_UPPER"}).anchor
        == "N20000237"
    )
    with pytest.raises(GeographyConflictError):
        resolve(
            "uk",
            {"local_authority": "ANTRIM_AND_NEWTOWNABBEY", "brma": "BELFAST"},
        )

    res_bf = resolve("uk", {"oa_code": "N20000795", "brma": "BELFAST"})
    assert res_bf.anchor == "N20000795"
    assert res_bf.attributes["brma"] == "BELFAST"
    with pytest.raises(GeographyConflictError):
        resolve("uk", {"oa_code": "N20000795", "brma": "CENTRAL_LONDON"})

    # Region + BRMA without explicit oa_code prefers a primary-BRMA OA
    ni_belfast = resolve("uk", {"region": "NORTHERN_IRELAND", "brma": "BELFAST"})
    assert ni_belfast.attributes["brma"] == "BELFAST"
    assert lookup("uk", [ni_belfast.anchor]).brma[0] == "BELFAST"

    # Plumbridge (N20001993, SDZ N21000453, Sperrin DEA / Derry & Strabane) is in SOUTH_WEST_NI
    res_plum = resolve("uk", {"oa_code": "N20001993", "brma": "SOUTH_WEST_NI"})
    assert res_plum.anchor == "N20001993"
    assert res_plum.attributes["brma"] == "SOUTH_WEST_NI"
    assert lookup("uk", ["N20001993"]).brma[0] == "SOUTH_WEST_NI"


def test_uk_region_alias_parity():
    for alias, expected in (
        ("Greater London", "LONDON"),
        ("GREATER_LONDON", "LONDON"),
        ("YORKSHIRE_HUMBER", "YORKSHIRE"),
        ("Yorkshire & the Humber", "YORKSHIRE"),
        ("East", "EAST_OF_ENGLAND"),
    ):
        res = resolve("uk", {"region": alias})
        assert res.attributes["region"] == expected


def _fields(constraints) -> tuple[str, ...]:
    with pytest.raises(GeographyConflictError) as caught:
        resolve("uk", constraints)
    return caught.value.fields


@pytest.mark.parametrize(
    ("bad", "fields"),
    [
        # Unknown codes and keys name the one input.
        ({"region": "ATLANTIS"}, ("region",)),
        ({"country": "MARS"}, ("country",)),
        ({"local_authority": "NOWHERE"}, ("local_authority",)),
        ({"brma": "NOWHERE"}, ("brma",)),
        ({"oa_code": "E99999999"}, ("oa_code",)),
        ({"local_authority_code": "E99999999"}, ("local_authority_code",)),
        ({"postcode": "AL2 1BB"}, ("postcode",)),
        # Two incompatible inputs name both, under the caller's own keys.
        (
            {"country": "SCOTLAND", "local_authority": "WESTMINSTER"},
            ("country", "local_authority"),
        ),
        ({"region": "LONDON", "brma": "MAIDSTONE"}, ("brma", "region")),
        ({"la_code_oa": "E09000033", "region": "WALES"}, ("la_code_oa", "region")),
        ({"oa_code": "N20000795", "brma": "CENTRAL_LONDON"}, ("brma", "oa_code")),
    ],
)
def test_uk_conflicts_name_the_inputs_in_conflict(bad, fields):
    assert _fields(bad) == fields


def test_uk_an_abolished_authority_is_named_under_the_callers_key():
    westminster_oa = resolve("uk", {"local_authority": "WESTMINSTER"}).anchor
    assert _fields({"local_authority": "CARLISLE", "oa_code": westminster_oa}) == (
        "local_authority",
        "oa_code",
    )
    assert _fields({"local_authority_code": "E07000028", "region": "LONDON"}) == (
        "local_authority_code",
        "region",
    )


def test_uk_three_way_empty_intersection_names_all_three_inputs():
    # South Gloucestershire, the constituency E14001394 and the Bath BRMA meet
    # pairwise, but no Output Area lies in all three.
    triple = {
        "local_authority_code": "E06000025",
        "constituency_code": "E14001394",
        "brma": "BATH",
    }
    for left, right in (
        ("local_authority_code", "constituency_code"),
        ("local_authority_code", "brma"),
        ("constituency_code", "brma"),
    ):
        resolve("uk", {left: triple[left], right: triple[right]})
    assert _fields(triple) == ("brma", "constituency_code", "local_authority_code")
