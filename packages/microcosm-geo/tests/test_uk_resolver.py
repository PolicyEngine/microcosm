"""Tests for the UK Output Area resolver inside microcosm-geo."""

from __future__ import annotations

import pytest

from microcosm.geo import GeographyConflictError, lookup, resolve


def test_uk_coarse_and_exact_resolution_across_all_four_nations():
    # Default unconstrained household resolves cleanly inside London (not Maidstone!)
    default_uk = resolve("uk", {})
    assert default_uk.country == "uk"
    assert default_uk.anchor_name == "oa_code"
    assert default_uk.attributes["region"] == "LONDON"
    assert default_uk.attributes["country"] == "ENGLAND"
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

    # Full postcode -> Westminster / Central London
    westminster = resolve("uk", {"postcode": "SW1A 1AA"})
    assert westminster.attributes["region"] == "LONDON"
    assert westminster.attributes["local_authority"] == "WESTMINSTER"
    assert westminster.attributes["brma"] == "CENTRAL_LONDON"
    assert westminster.attributes["postcode_district"] == "SW1A"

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

    # Exact OA lookup round-trips identically
    attrs = lookup(
        "uk", [westminster.anchor, edinburgh.anchor, cardiff.anchor, belfast.anchor, ""]
    )
    assert attrs.matched.tolist() == [True, True, True, True, False]
    assert attrs.country.tolist() == [
        "ENGLAND",
        "SCOTLAND",
        "WALES",
        "NORTHERN_IRELAND",
        "",
    ]
    assert attrs.brma.tolist() == [
        "CENTRAL_LONDON",
        "LOTHIAN",
        "CARDIFF",
        "BELFAST",
        "",
    ]


@pytest.mark.parametrize(
    "bad",
    [
        {"region": "LONDON", "brma": "MAIDSTONE"},
        {"country": "SCOTLAND", "local_authority": "WESTMINSTER"},
        {"region": "WALES", "postcode": "EH1 1AA"},
        {"country": "NORTHERN_IRELAND", "brma": "CENTRAL_LONDON"},
        {"oa_code": "E99999999"},
        {"region": "ATLANTIS"},
    ],
)
def test_uk_conflicts_raise(bad):
    with pytest.raises(GeographyConflictError):
        resolve("uk", bad)
