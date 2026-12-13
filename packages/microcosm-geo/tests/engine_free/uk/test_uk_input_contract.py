"""The UK resolver's input contract: keys, bytes, unknown codes and the default."""

from __future__ import annotations

from pathlib import Path

import pytest

from microcosm.geo import GeographyConflictError, resolve, write_flat_spine_npz
from microcosm.geo.countries.uk import UKGeographyResolver


@pytest.mark.parametrize("other", [{}, {"region": "LONDON"}])
def test_an_unknown_key_raises_even_when_its_value_is_none(other):
    with pytest.raises(GeographyConflictError) as caught:
        resolve("uk", {"made_up": None, **other})
    assert caught.value.fields == ("made_up",)
    assert str(caught.value) == "Unknown UK geography constraint 'made_up'."


# Every UK branch reads its value through _as_text, which turns None into "",
# so no UK key rejects None and this case cannot tell the skip from that.
def test_a_known_key_whose_value_is_none_is_still_skipped():
    assert resolve("uk", {"region": None}).anchor == resolve("uk", {}).anchor


@pytest.mark.parametrize(
    "key", ["brma", "la_code_oa", "local_authority", "oa_code", "region"]
)
def test_bytes_that_are_not_utf8_name_their_input(key):
    with pytest.raises(GeographyConflictError) as caught:
        resolve("uk", {key: b"\xff"})
    assert caught.value.fields == (key,)
    assert isinstance(caught.value.__cause__, UnicodeDecodeError)
    assert str(caught.value).startswith(f"Invalid {key}=b'\\xff': ")


def test_utf8_bytes_are_still_read_as_text():
    res = resolve("uk", {"local_authority": b"WESTMINSTER"})
    assert res.attributes["local_authority"] == "WESTMINSTER"


@pytest.mark.parametrize(
    ("bad", "fields"),
    [
        ({"country": "ENGLAND", "la_code_oa": "E99999999"}, ("la_code_oa",)),
        ({"country": "ENGLAND", "lsoa_code": "E01999999"}, ("lsoa_code",)),
    ],
)
def test_a_code_that_matches_no_output_area_names_only_its_input(bad, fields):
    with pytest.raises(GeographyConflictError) as caught:
        resolve("uk", bad)
    assert caught.value.fields == fields


def test_an_earlier_incompatible_pair_is_named_in_place_of_a_later_unknown_code():
    # E06000025 is in England. Inputs are applied in sorted key order, and
    # matching stops at the first one that empties the intersection, so the
    # unknown LSOA is never reached.
    bad = {"country": "WALES", "la_code_oa": "E06000025", "lsoa_code": "E01999999"}
    with pytest.raises(GeographyConflictError) as caught:
        resolve("uk", bad)
    assert caught.value.fields == ("country", "la_code_oa")


def test_an_unknown_code_leaves_the_message_unchanged():
    with pytest.raises(GeographyConflictError) as caught:
        resolve("uk", {"country": "ENGLAND", "la_code_oa": "E99999999"})
    assert str(caught.value) == (
        "Incompatible or unknown UK geographic inputs {'country': 'ENGLAND', "
        "'la_code_oa': 'E99999999'}: No populated oa_code matches constraints: "
        "[country='ENGLAND', local_authority_code='E99999999']."
    )


def test_the_no_input_default_names_no_field(tmp_path: Path):
    path = write_flat_spine_npz(
        tmp_path / "toy_uk_oa_spine.npz",
        anchors=["E00000001", "S00000001"],
        columns={"region": ["LONDON", "SCOTLAND"]},
        populated=[False, True],
        anchor_name="oa_code",
        country="uk",
    )
    resolver = UKGeographyResolver(spine_path=path)
    # The caller who supplies the default's own input is named.
    with pytest.raises(GeographyConflictError) as given:
        resolver.resolve({"region": "LONDON"})
    assert given.value.fields == ("region",)

    # With no argument and no input, nothing the caller gave is named.
    with pytest.raises(GeographyConflictError) as caught:
        resolver.default_anchor()
    assert caught.value.fields == ()
    assert str(caught.value) == str(given.value)
    with pytest.raises(GeographyConflictError) as empty:
        resolver.resolve({})
    assert empty.value.fields == ()
