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
    allerdale = resolve("uk", {"local_authority": "ALLERDALE"})
    assert allerdale.anchor != carlisle.anchor

    harrogate = resolve("uk", {"local_authority": "HARROGATE"})
    assert harrogate.attributes["local_authority"] == "NORTH_YORKSHIRE"
    assert harrogate.aliases_applied == {"local_authority": "HARROGATE->NORTH_YORKSHIRE"}

    # NI multi-BRMA LGD overlap via 100% OGL v3.0 DEA2014 mapping
    lisburn_belfast = resolve(
        "uk", {"local_authority": "LISBURN_AND_CASTLEREAGH", "brma": "BELFAST"}
    )
    assert lisburn_belfast.anchor.startswith("N")
    assert lisburn_belfast.attributes["local_authority"] == "LISBURN_AND_CASTLEREAGH"
    assert lisburn_belfast.attributes["brma"] == "BELFAST"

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
