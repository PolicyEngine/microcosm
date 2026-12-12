"""Properties of the US and UK resolvers, checked on fixed samples of the shipped spines.

The samples come from a seeded NumPy generator, so every run checks the same
blocks and Output Areas. Each sample also holds a row a random draw can miss:
the first populated Puerto Rico block, or a Northern Ireland Data Zone. Each
property is a statement about every anchor; the samples are evidence for it,
not a proof.
"""

from __future__ import annotations

import numpy as np
import pytest

from microcosm.geo import GeographyConflictError, resolve
from microcosm.geo.countries import uk as uk_module
from microcosm.geo.countries import us as us_module

US_CODES = ("state_code", "county_fips", "tract_geoid", "zcta", "cbsa_code")
US_CODES += ("congressional_district_geoid", "place_fips", "sldu", "sldl", "puma")
US_CODES += ("school_district",)
UK_CODES = ("lsoa_code", "msoa_code", "local_authority_code", "local_authority")
UK_CODES += ("ward_code", "constituency_code", "region_code", "region", "country")
UK_CODES += ("itl3_code", "itl2_code", "itl1_code", "brma")
SAMPLES = 24
#: A Northern Ireland Data Zone (Belfast).
NI_DATA_ZONE = "N20000795"
#: A 2020 Census block whose whole run in the spine has no populated block.
US_UNPOPULATED_BLOCK = "010010201001007"


def _digits(value: int, width: int) -> str:
    return f"{value:0{width}d}" if value > 0 else ""


def _own_codes(country: str, anchor: str) -> dict[str, object]:
    """The anchor's coarser codes, read from its spine row, with blank codes left out."""
    if country == "us":
        spine = us_module.load_us_spine()
        row = spine.find_anchor_index(anchor)
        assert row is not None, anchor

        def value(column: str):
            return spine.get_value_at(row, column)

        codes = {
            "state_code": us_module.STATE_FIPS_TO_CODE[value("state_fips")],
            "county_fips": _digits(value("county_fips"), 5),
            "tract_geoid": _digits(value("tract_geoid"), 11),
            "zcta": _digits(value("zcta"), 5),
            "cbsa_code": _digits(value("cbsa_code"), 5),
            "congressional_district_geoid": value("congressional_district_geoid"),
            "place_fips": _digits(value("place_fips"), 5),
            "sldu": value("sldu"),
            "sldl": value("sldl"),
            "puma": _digits(value("puma"), 7),
            "school_district": _digits(value("school_district"), 7),
        }
    else:
        spine = uk_module.load_uk_spine()
        row = spine.find_anchor_index(anchor)
        assert row is not None, anchor
        codes = {k: spine.get_value_at(row, k) for k in UK_CODES}
    return {k: v for k, v in codes.items() if v not in ("", 0)}


def _five_digit_puma(block: str) -> str:
    """The block's 5-digit PUMA code, read from its spine row."""
    spine = us_module.load_us_spine()
    puma = spine.get_value_at(spine.find_anchor_index(block), "puma")
    return _digits(puma % 100_000, 5)


def _materialized_codes(country: str, anchor_name: str, anchor: str) -> dict:
    """The same codes as ``resolve`` reports them for the exact anchor.

    ``resolve`` reports the US PUMA twice: the 7-digit ``puma_geoid``, the form
    ``_own_codes`` holds, and the 5-digit ``puma``, checked against the spine here.
    """
    attrs = resolve(country, {anchor_name: anchor}).attributes
    if country == "us":
        assert attrs["puma"] == _five_digit_puma(anchor), anchor
        attrs = {**attrs, "puma": attrs["puma_geoid"]}
    names = US_CODES if country == "us" else UK_CODES
    return {k: attrs[k] for k in names if attrs[k] not in ("", 0)}


def _sample(country: str) -> list[str]:
    spine = (us_module.load_us_spine if country == "us" else uk_module.load_uk_spine)()
    rows = np.flatnonzero(spine.populated_mask)
    picked = np.random.default_rng(1911).choice(rows, SAMPLES, replace=False)
    if country == "us":
        puerto_rico = spine.populated_mask & (spine.int_columns["state_fips"] == 72)
        fixed = [int(np.flatnonzero(puerto_rico)[0])]
    else:
        fixed = [spine.find_anchor_index(NI_DATA_ZONE)]
    return sorted({spine.format_anchor_at(int(i)) for i in [*picked, *fixed]})


def _minimum_anchor(country: str, codes: dict[str, object]) -> str:
    """The smallest populated anchor whose columns equal ``codes``, found directly."""
    if country == "us":
        spine = us_module.load_us_spine()
        columns = {"state_code": "state_fips", "zcta": "zcta", "puma": "puma"}
        mask = spine.populated_mask.copy()
        for key, value in codes.items():
            column = columns.get(key, key)
            if key == "state_code":
                value = us_module.STATE_CODE_TO_FIPS[str(value)]
            if column in spine.cat_columns:
                ids, _, vocab_to_id = spine.cat_columns[column]
                mask &= ids == vocab_to_id[str(value)]
            else:
                mask &= spine.int_columns[column] == int(value)
        return f"{int(spine.first_populated_anchor[mask].min()):015d}"
    spine = uk_module.load_uk_spine()
    mask = spine.populated_mask.copy()
    for key, value in codes.items():
        ids, vocab, _ = spine.cat_columns[key]
        mask &= vocab[ids] == value
    assert mask.any(), codes
    # NumPy has no minimum loop for unicode arrays; Python's min compares the codes as text.
    return min(spine.anchors[mask].tolist())


@pytest.mark.parametrize(
    ("country", "anchor_name"), [("us", "block_geoid"), ("uk", "oa_code")]
)
def test_an_anchors_own_coarser_codes_select_a_set_that_contains_it(
    country, anchor_name
):
    for anchor in _sample(country):
        codes = _own_codes(country, anchor)
        assert _materialized_codes(country, anchor_name, anchor) == codes
        coarse = resolve(country, codes)
        assert coarse.anchor <= anchor
        found = _own_codes(country, coarse.anchor)
        assert {k: found.get(k) for k in codes} == codes
        assert resolve(country, {**codes, anchor_name: anchor}).anchor == anchor


def test_an_unpopulated_blocks_own_codes_resolve_exactly_to_it():
    # An exact block is returned as given, populated or not. Its own coarser
    # codes alone need not resolve to it: coarse input selects populated blocks.
    codes = _own_codes("us", US_UNPOPULATED_BLOCK)
    assert _materialized_codes("us", "block_geoid", US_UNPOPULATED_BLOCK) == codes
    exact = resolve("us", {**codes, "block_geoid": US_UNPOPULATED_BLOCK})
    assert exact.anchor == US_UNPOPULATED_BLOCK


@pytest.mark.parametrize("country", ["us", "uk"])
def test_resolution_ignores_key_order_and_returns_the_minimum_anchor(country):
    rng = np.random.default_rng(2026)
    cached = (
        us_module._resolve_us_canonical_cached
        if country == "us"
        else uk_module._resolve_uk_canonical_cached
    )
    for anchor in _sample(country):
        own = _own_codes(country, anchor)
        picked = rng.choice(sorted(own), size=min(3, len(own)), replace=False)
        keys = sorted(str(k) for k in picked)
        orders = [keys, keys[::-1], [str(k) for k in rng.permutation(keys)]]
        results = []
        for order in orders:
            cached.cache_clear()
            results.append(resolve(country, {k: own[k] for k in order}))
        assert (
            len({(r.anchor, tuple(sorted(r.attributes.items()))) for r in results}) == 1
        )
        assert results[0].anchor == _minimum_anchor(country, {k: own[k] for k in keys})


def test_us_codes_from_two_states_conflict_and_name_both_inputs():
    blocks = _sample("us")
    # Pair each block with the next sampled block, cyclically, in another state.
    for i, first in enumerate(blocks):
        second = next(b for b in blocks[i + 1 :] + blocks[:i] if b[:2] != first[:2])
        one = _own_codes("us", first)
        two = _own_codes("us", second)
        for left, right in (
            ("state_code", "county_fips"),
            ("county_fips", "tract_geoid"),
        ):
            with pytest.raises(GeographyConflictError) as caught:
                resolve("us", {left: one[left], right: two[right]})
            assert caught.value.fields == tuple(sorted((left, right)))


def test_uk_codes_from_two_countries_conflict_and_name_both_inputs():
    spine = uk_module.load_uk_spine()
    ids, vocab, _ = spine.cat_columns["country"]
    rng = np.random.default_rng(1911)
    by_country = {
        name: str(
            spine.anchors[
                rng.choice(np.flatnonzero((vocab[ids] == name) & spine.populated_mask))
            ]
        )
        for name in ("ENGLAND", "WALES", "SCOTLAND", "NORTHERN_IRELAND")
    }
    for first, second in zip(
        by_country.values(),
        list(by_country.values())[1:] + [by_country["ENGLAND"]],
        strict=True,
    ):
        one = _own_codes("uk", first)
        two = _own_codes("uk", second)
        for left, right in (
            ("country", "local_authority_code"),
            ("region_code", "lsoa_code"),
        ):
            with pytest.raises(GeographyConflictError) as caught:
                resolve("uk", {left: one[left], right: two[right]})
            assert caught.value.fields == tuple(sorted((left, right)))
