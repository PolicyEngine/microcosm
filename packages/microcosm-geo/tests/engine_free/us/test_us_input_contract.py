"""The US resolver's input contract: exact blocks, keys, bytes, unknown codes and the default."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from microcosm.geo import GeographyConflictError, lookup, resolve
from microcosm.geo.countries.us import USGeographyResolver, load_us_spine

#: A 2020 Census block whose whole run in the spine has no populated block.
UNPOPULATED_BLOCK = "010010201001007"


def test_an_exact_block_in_an_unpopulated_run_resolves_to_itself():
    spine = load_us_spine()
    row = spine.find_anchor_index(UNPOPULATED_BLOCK)
    assert row is not None
    assert not spine.populated_mask[row]

    res = resolve("us", {"block_geoid": UNPOPULATED_BLOCK})
    assert res.anchor == UNPOPULATED_BLOCK
    assert res.attributes["block_geoid"] == UNPOPULATED_BLOCK
    assert lookup("us", [UNPOPULATED_BLOCK]).matched.tolist() == [True]


@pytest.mark.parametrize("other", [{}, {"state_code": "CA"}])
def test_an_unknown_key_raises_even_when_its_value_is_none(other):
    with pytest.raises(GeographyConflictError) as caught:
        resolve("us", {"made_up": None, **other})
    assert caught.value.fields == ("made_up",)
    assert str(caught.value) == "Unknown US geography constraint 'made_up'."


# state_code's own branch also ignores None; in_nyc's rejects it, so that case
# passes only while the None skip covers known keys.
@pytest.mark.parametrize("key", ["state_code", "in_nyc"])
def test_a_known_key_whose_value_is_none_is_still_skipped(key):
    assert resolve("us", {key: None}).anchor == resolve("us", {}).anchor


@pytest.mark.parametrize(
    "key", ["block_geoid", "county", "in_nyc", "state_code", "zip_code"]
)
def test_bytes_that_are_not_utf8_name_their_input(key):
    with pytest.raises(GeographyConflictError) as caught:
        resolve("us", {key: b"\xff"})
    assert caught.value.fields == (key,)
    assert isinstance(caught.value.__cause__, UnicodeDecodeError)
    assert str(caught.value).startswith(f"Invalid {key}=b'\\xff': ")


def test_utf8_bytes_are_still_read_as_text():
    assert resolve("us", {"zip_code": b"75201"}).attributes["zcta"] == "75201"


@pytest.mark.parametrize("key", ["county", "county_str"])
def test_a_custom_county_resolver_is_not_called_for_bytes_that_are_not_utf8(key):
    calls = []

    def county_resolver(name, raw):
        calls.append((name, raw))
        return "35013"

    resolver = USGeographyResolver(county_resolver=county_resolver)
    # "Doña Ana" in Latin-1, which is not UTF-8.
    with pytest.raises(GeographyConflictError) as caught:
        resolver.resolve({key: b"Do\xf1a Ana"})
    assert caught.value.fields == (key,)
    assert isinstance(caught.value.__cause__, UnicodeDecodeError)
    assert calls == []

    # The same resolver is still called for text.
    assert resolver.resolve({key: "Doña Ana"}).attributes["county_fips"] == "35013"
    assert calls == [(key, "Doña Ana")]


#: One digit more than Python converts from a decimal string to an int by
#: default (``sys.get_int_max_str_digits()`` is 4300).
OVERLONG_DIGITS = "9" * 4301


@pytest.mark.parametrize(
    ("given", "key", "message"),
    [
        # Each state key reads its digits as a state FIPS code.
        pytest.param(
            {"state_code": OVERLONG_DIGITS},
            "state_code",
            "Unknown state_code",
            id="state_code",
        ),
        pytest.param(
            {"state_fips": OVERLONG_DIGITS},
            "state_fips",
            "Unknown state_fips",
            id="state_fips",
        ),
        pytest.param(
            {"state_name": OVERLONG_DIGITS},
            "state_name",
            "Unknown state_name",
            id="state_name",
        ),
        pytest.param(
            {"state_code_str": OVERLONG_DIGITS},
            "state_code_str",
            "Unknown state_code_str",
            id="state_code_str",
        ),
        # An Armed Forces address first reads state_fips to skip a zero.
        pytest.param(
            {"state_code": "AE", "state_fips": OVERLONG_DIGITS},
            "state_fips",
            "Unknown state_fips",
            id="armed_forces_state_fips",
        ),
        pytest.param(
            {"congressional_district_geoid": OVERLONG_DIGITS},
            "congressional_district_geoid",
            "Invalid congressional_district_geoid",
            id="congressional_district_geoid",
        ),
    ],
)
def test_digits_past_the_int_conversion_limit_name_their_input(given, key, message):
    # Hold the limit at Python's default, so a PYTHONINTMAXSTRDIGITS or
    # -X int_max_str_digits setting in the caller cannot let the digits through.
    saved = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    try:
        with pytest.raises(GeographyConflictError) as caught:
            resolve("us", given)
    finally:
        sys.set_int_max_str_digits(saved)
    assert caught.value.fields == (key,)
    assert str(caught.value) == f"{message}={OVERLONG_DIGITS!r}."
    assert type(caught.value.__cause__) is ValueError


@pytest.mark.parametrize(
    ("bad", "fields"),
    [
        # A ZCTA that is not a 2020 ZCTA.
        ({"state_code": "CA", "zcta": "99999"}, ("zcta",)),
        # A 2020 ZCTA whose blocks are all unpopulated, with its own state.
        ({"state_code": "FL", "zcta": "32899"}, ("zcta",)),
        # A tract that does not exist, on the 3-digit ZIP prefix path.
        (
            {"three_digit_zip_code": "840", "tract_geoid": "49999999999"},
            ("tract_geoid",),
        ),
    ],
)
def test_a_code_that_matches_no_populated_block_names_only_its_input(bad, fields):
    with pytest.raises(GeographyConflictError) as caught:
        resolve("us", bad)
    assert caught.value.fields == fields


# Zero is the spine's missing-value marker for the place, CBSA and PUMA columns,
# so a zero code would select a block outside any place, CBSA or PUMA. It is
# refused, naming its input. Five zeros stay an explicit omission.
@pytest.mark.parametrize(
    ("key", "value"),
    [
        pytest.param("place_fips", "0", id="place_str_0"),
        pytest.param("place_fips", "000", id="place_str_000"),
        pytest.param("place_fips", 0, id="place_int_0"),
        # A seven-digit place GEOID: state 06 with place 00000.
        pytest.param("place_fips", "0600000", id="place_geoid_0600000"),
        pytest.param("cbsa_code", "0", id="cbsa_str_0"),
        pytest.param("cbsa_code", 0, id="cbsa_int_0"),
        pytest.param("puma", "0", id="puma_str_0"),
        pytest.param("puma", "0000000", id="puma_geoid_0000000"),
    ],
)
def test_a_zero_place_cbsa_or_puma_code_raises_naming_its_input(key, value):
    with pytest.raises(GeographyConflictError) as caught:
        resolve("us", {key: value})
    assert caught.value.fields == (key,)
    assert str(caught.value) == f"Invalid {key}={value!r}."


@pytest.mark.parametrize("key", ["place_fips", "cbsa_code", "puma"])
def test_five_zeros_still_mean_the_input_is_omitted(key):
    assert resolve("us", {key: "00000"}).anchor == resolve("us", {}).anchor


def test_an_earlier_incompatible_pair_is_named_in_place_of_a_later_unknown_code():
    # Inputs are applied in sorted key order, and matching stops at the first
    # one that empties the intersection, so the unknown ZCTA is never reached.
    with pytest.raises(GeographyConflictError) as caught:
        resolve("us", {"county_fips": "36061", "state_code": "CA", "zcta": "99999"})
    assert caught.value.fields == ("county_fips", "state_code")


def test_an_unknown_code_leaves_the_message_unchanged():
    with pytest.raises(GeographyConflictError) as caught:
        resolve("us", {"state_code": "CA", "zcta": "99999"})
    assert str(caught.value) == (
        "Incompatible or unknown geographic inputs {'state_code': 'CA', "
        "'zcta': '99999'}: No populated block_geoid matches constraints: "
        "[state_fips=6, zcta=99999]."
    )


def test_an_unknown_code_on_the_zip_prefix_path_leaves_the_message_unchanged():
    with pytest.raises(GeographyConflictError) as caught:
        resolve("us", {"three_digit_zip_code": "840", "tract_geoid": "49999999999"})
    assert str(caught.value) == (
        "Incompatible or unknown geographic inputs {'three_digit_zip_code': "
        "'840', 'tract_geoid': '49999999999'}: No populated block_geoid matches "
        "constraints: [three_digit_zip_code=840, tract_geoid=49999999999]."
    )


def _spine_with_no_populated_california_block(tmp_path: Path) -> Path:
    """Write a two-run spine: one unpopulated California block, one populated New York block."""
    path = tmp_path / "toy_us_block_spine.npz"
    starts = np.array([60014001001000, 360610001001000], dtype=np.int64)
    zeros = np.zeros(len(starts), dtype=np.int32)
    np.savez(
        path,
        start_block_deltas=np.diff(starts, prepend=0),
        block_span=np.zeros(len(starts), dtype=np.int64),
        first_populated_offset=np.array([-1, 0], dtype=np.int64),
        place_fips=zeros,
        cbsa_code=zeros,
        zcta=zeros,
        congressional_district_geoid=zeros.astype(np.int16),
        sldu_id=zeros.astype(np.int16),
        sldl_id=zeros.astype(np.int16),
        sld_vocab=np.array([""], dtype="U3"),
        puma=zeros,
        school_district=zeros,
    )
    return path


def test_the_no_input_default_names_no_field(tmp_path: Path):
    resolver = USGeographyResolver(
        spine_path=_spine_with_no_populated_california_block(tmp_path)
    )
    # The caller who supplies the default's own input is named.
    with pytest.raises(GeographyConflictError) as given:
        resolver.resolve({"state_fips": 6})
    assert given.value.fields == ("state_fips",)

    # With no argument and no input, nothing the caller gave is named.
    with pytest.raises(GeographyConflictError) as caught:
        resolver.default_anchor()
    assert caught.value.fields == ()
    assert str(caught.value) == str(given.value)
    with pytest.raises(GeographyConflictError) as empty:
        resolver.resolve({})
    assert empty.value.fields == ()
