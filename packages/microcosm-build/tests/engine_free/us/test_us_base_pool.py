import hashlib
import json
import pickle
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.base_pool import (
    ACS_2024_1YR_SPINE,
    ASEC_PUF_SPINE,
    DEFAULT_ACS_POOL_PEAK_LIMIT_BYTES,
    estimate_optional_acs_pool_peak_bytes,
    spine_column,
    with_optional_acs_spine,
)
from microcosm.build.us_runtime.county_vintage import (
    COUNTY_FIPS_2023_COLUMN,
    county_fips_2023_from_tracts,
    load_ct_planning_region_by_tract,
)
from microcosm.build.us_runtime.puf_support import (
    support_channel_column,
    support_clone_index_column,
    support_source_id_column,
)
from microcosm.build.us_runtime.puma_ladder import UsPumaLadder
from microcosm.frame import US_SCHEMA, EntitySchema, Frame, WeightKind, Weights
from test_support.microcosm_build.frame_contents import frame_contents_sha256
from test_support.paths import paths_for

BASE_HOUSEHOLD_MASS = 400.0
ACS_RAW_HOUSEHOLD_MASS = 50.0
DEFAULT_ACS_SHARE = 0.5
QUARTER_ACS_SHARE = 0.25
MEMORY_BENCHMARK_ROWS = 25_000
MEMORY_BENCHMARK_COLUMNS_PER_SPINE = 48
#: The join may add at most this multiple of the pooled tables' bytes (3.1 · 3:
#: it held 2.7 to 2.8 times before). The fixed allowance applies to the
#: process's resident memory only, not to the traced allocations.
MEMORY_POOLED_TABLE_MULTIPLE = 1.25
MEMORY_FIXED_ALLOWANCE_BYTES = 32 * 1024 * 1024


def _base_frame(
    *,
    support_metadata: bool = True,
    weight_kind: WeightKind = WeightKind.DESIGN,
) -> Frame:
    tables = {
        "person": pd.DataFrame(
            {
                "person_id": [1, 2, 3],
                "person_household_id": [1, 1, 2],
                "person_tax_unit_id": [10, 10, 20],
                "person_spm_unit_id": [100, 100, 200],
                "person_family_id": [1_000, 1_000, 2_000],
                "person_marital_unit_id": [10_000, 10_000, 20_000],
                "base_only_income": [10.0, 20.0, 30.0],
            }
        ),
        "household": pd.DataFrame({"household_id": [1, 2], "state_fips": [1, 1]}),
        "tax_unit": pd.DataFrame({"tax_unit_id": [10, 20]}),
        "spm_unit": pd.DataFrame({"spm_unit_id": [100, 200]}),
        "family": pd.DataFrame({"family_id": [1_000, 2_000]}),
        "marital_unit": pd.DataFrame({"marital_unit_id": [10_000, 20_000]}),
    }
    if support_metadata:
        _add_support_metadata(tables, channel="asec")
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                np.asarray([100.0, 300.0]),
                weight_kind,
            )
        },
        pd.Series(["asec_2024", "asec_2024", "asec_2023"]),
    )


def _acs_frame(
    *,
    state_fips: int = 1,
    puma: str = "0100101",
    support_metadata: bool = False,
    conflicting_support_metadata: bool = False,
    weight_kind: WeightKind = WeightKind.DESIGN,
) -> Frame:
    tables = {
        "person": pd.DataFrame(
            {
                "person_id": [1, 2],
                "person_household_id": [1, 1],
                "person_tax_unit_id": [10, 10],
                "person_spm_unit_id": [100, 100],
                "person_family_id": [1_000, 1_000],
                "person_marital_unit_id": [10_000, 10_000],
                "acs_only_income": [40.0, 50.0],
            }
        ),
        "household": pd.DataFrame(
            {
                "household_id": [1],
                "state_fips": [state_fips],
                "puma": [puma],
            }
        ),
        "tax_unit": pd.DataFrame({"tax_unit_id": [10]}),
        "spm_unit": pd.DataFrame({"spm_unit_id": [100]}),
        "family": pd.DataFrame({"family_id": [1_000]}),
        "marital_unit": pd.DataFrame({"marital_unit_id": [10_000]}),
    }
    if support_metadata or conflicting_support_metadata:
        _add_support_metadata(tables, channel=ACS_2024_1YR_SPINE)
    if conflicting_support_metadata:
        tables["person"][support_source_id_column("person")] += 10_000
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                np.asarray([ACS_RAW_HOUSEHOLD_MASS]),
                weight_kind,
            )
        },
    )


def _one_person_household_frame(
    weights: np.ndarray,
    *,
    extra_prefix: str | None = None,
    n_extra_columns: int = 0,
) -> Frame:
    ids = np.arange(1, len(weights) + 1, dtype=np.int64)
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": ids,
            "person_tax_unit_id": ids,
            "person_spm_unit_id": ids,
            "person_family_id": ids,
            "person_marital_unit_id": ids,
        }
    )
    if extra_prefix is not None:
        for index in range(n_extra_columns):
            person[f"{extra_prefix}_{index}"] = ids.astype(np.float64)
    return Frame(
        {
            "person": person,
            "household": pd.DataFrame({"household_id": ids}),
            "tax_unit": pd.DataFrame({"tax_unit_id": ids}),
            "spm_unit": pd.DataFrame({"spm_unit_id": ids}),
            "family": pd.DataFrame({"family_id": ids}),
            "marital_unit": pd.DataFrame({"marital_unit_id": ids}),
        },
        US_SCHEMA,
        {"household": Weights(weights, WeightKind.DESIGN)},
    )


def _add_support_metadata(
    tables: dict[str, pd.DataFrame],
    *,
    channel: str,
) -> None:
    for entity, table in tables.items():
        entity_id = US_SCHEMA.entity_id_column(entity)
        table[support_source_id_column(entity)] = table[entity_id]
        table[support_channel_column(entity)] = channel
        table[support_clone_index_column(entity)] = 0


def _test_puma_ladder() -> UsPumaLadder:
    puma = np.asarray([100_101, 100_202], dtype=np.int64)
    population = np.asarray([40.0, 60.0])
    return UsPumaLadder(
        puma=puma,
        puma_population=population,
        cd_overlap_puma=puma.copy(),
        cd_overlap_cd=np.asarray([101, 102], dtype=np.int64),
        cd_overlap_population=population.copy(),
        county_overlap_puma=puma.copy(),
        county_overlap_county=np.asarray([1_001, 1_003], dtype=np.int32),
        county_overlap_population=population.copy(),
        tract_overlap_puma=puma.copy(),
        tract_overlap_tract=np.asarray([1_001_000_100, 1_003_000_100], dtype=np.int64),
        tract_overlap_population=population.copy(),
        metadata={
            "schema_version": 1,
            "kind": "us_puma_ladder",
            "puma_vintage": "2020_puma",
            "sampling_basis": "population",
            "layers": {
                "congressional_district": {"vintage": "119th_congress"},
                "county": {"vintage": "2020_census"},
                "tract": {"vintage": "2020_census"},
            },
        },
    )


def _shift_frame_ids(frame: Frame, offset: int) -> Frame:
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"][US_SCHEMA.person_id_column] += offset
    for group in US_SCHEMA.group_entities:
        tables[group][US_SCHEMA.id_column(group)] += offset
        tables["person"][US_SCHEMA.membership_column(group)] += offset
    return Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
    )


def _frame_digest(frame: Frame) -> str:
    payload = (
        [(entity, frame.table(entity)) for entity in frame.entities],
        [
            (
                entity,
                frame.weights_for(entity).values,
                frame.weights_for(entity).kind.value,
            )
            for entity in frame.weighted_entities
        ],
        frame.strata,
        frame.mass_log,
    )
    return hashlib.sha256(pickle.dumps(payload, protocol=5)).hexdigest()


def test__given_no_acs__then_base_object_and_bytes_are_unchanged() -> None:
    # Given
    base = _base_frame()
    digest_before = _frame_digest(base)

    # When
    result = with_optional_acs_spine(
        base,
        None,
        acs_share="not validated on the identity path",
        max_peak_bytes=0,
        puma_ladder=_test_puma_ladder(),
        geography_seed=-1,
    )

    # Then
    assert result is base
    assert _frame_digest(result) == digest_before
    for entity in base.entities:
        assert spine_column(entity) not in base.table(entity)


def test__given_mixed_spines__then_ladder_keeps_acs_puma_and_assigns_asec() -> None:
    # Given
    base = _base_frame()
    acs = _acs_frame()
    ladder = _test_puma_ladder()

    # When
    first = with_optional_acs_spine(
        base,
        acs,
        puma_ladder=ladder,
        geography_seed=17,
        expected_congressional_district_vintage="119th_congress",
    )
    second = with_optional_acs_spine(
        base,
        _acs_frame(),
        puma_ladder=ladder,
        geography_seed=17,
        expected_congressional_district_vintage="119th_congress",
    )

    # Then
    geography = [
        "state_fips",
        "puma",
        "congressional_district_geoid",
        "county_fips",
    ]
    pd.testing.assert_frame_equal(
        first.table("household")[geography],
        second.table("household")[geography],
    )
    household = first.table("household")
    acs_row = household[household[spine_column("household")].eq(ACS_2024_1YR_SPINE)]
    assert acs_row["puma"].tolist() == ["0100101"]
    assert acs_row["congressional_district_geoid"].tolist() == [101]
    assert acs_row["county_fips"].tolist() == ["01001"]

    asec_rows = household[household[spine_column("household")].eq(ASEC_PUF_SPINE)]
    assert set(asec_rows["puma"]).issubset({"0100101", "0100202"})
    assert asec_rows["puma"].str.startswith("01").all()
    assert asec_rows["county_fips"].str.startswith("01").all()
    assert household["state_fips"].eq(1).all()


def _assigned_geography_base_frame(
    *,
    state_fips: int = 1,
    tracts: list[str] | None = None,
    congressional_districts: list[int] | None = None,
    counties: list[str] | None = None,
    calibration_counties: list[str] | None = None,
    drop_columns: list[str] | None = None,
) -> Frame:
    """A base frame whose donor households carry block-ladder geography."""

    base = _base_frame()
    tables = {entity: base.table(entity).copy() for entity in base.entities}
    household = tables["household"]
    household["state_fips"] = state_fips
    household["tract_geoid"] = tracts or ["01001000100", "01003000100"]
    household["congressional_district_geoid"] = congressional_districts or [
        101,
        102,
    ]
    household["county_fips"] = counties or ["01001", "01003"]
    if calibration_counties is not None:
        household[COUNTY_FIPS_2023_COLUMN] = calibration_counties
    for column in drop_columns or []:
        household.drop(columns=[column], inplace=True)
    return Frame(
        tables,
        US_SCHEMA,
        {entity: base.weights_for(entity) for entity in base.weighted_entities},
        base.strata,
    )


def test__given_donor_assigned_geography__then_pool_preserves_it_and_derives_puma() -> (
    None
):
    # Given: household 2's assigned district (102) can never be drawn from
    # its tract's PUMA (0100101 only overlaps district 101 in the test
    # ladder), so surviving the pool proves preservation rather than a
    # coincidental draw. Counties must cohere with the tract prefix.
    base = _assigned_geography_base_frame(
        tracts=["01001000100", "01001000100"],
        congressional_districts=[101, 102],
        counties=["01001", "01001"],
    )
    acs = _acs_frame()

    # When
    result = with_optional_acs_spine(
        base,
        acs,
        puma_ladder=_test_puma_ladder(),
        geography_seed=17,
        expected_congressional_district_vintage="119th_congress",
    )

    # Then
    household = result.table("household")
    donor = household[household[spine_column("household")].eq(ASEC_PUF_SPINE)]
    assert donor["puma"].tolist() == ["0100101", "0100101"]
    assert donor["congressional_district_geoid"].tolist() == [101, 102]
    assert donor["county_fips"].tolist() == ["01001", "01001"]
    assert donor["tract_geoid"].tolist() == ["01001000100", "01001000100"]
    acs_row = household[household[spine_column("household")].eq(ACS_2024_1YR_SPINE)]
    assert acs_row["puma"].tolist() == ["0100101"]
    assert acs_row["congressional_district_geoid"].tolist() == [101]
    assert acs_row["county_fips"].tolist() == ["01001"]


def test__given_a_block_v1_donor__then_the_legacy_pool_keeps_its_block_geography() -> (
    None
):
    # Given: a block_v1 base's donors carry a block and the geography derived
    # from it beside the assigned triple. The County Files staging may run
    # the legacy rule on such a base, so the legacy pool must keep each
    # donor's own location rather than draw one.
    tracts = ["01001000100", "01001000100"]
    base = _assigned_geography_base_frame(
        tracts=tracts, congressional_districts=[101, 102], counties=["01001", "01001"]
    )
    tables = {entity: base.table(entity).copy() for entity in base.entities}
    blocks = ["010010001001000", "010010001002001"]
    tables["household"]["block_geoid"] = blocks
    tables["household"]["cbsa_code"] = ["33860", "33860"]
    base = Frame(
        tables,
        US_SCHEMA,
        {entity: base.weights_for(entity) for entity in base.weighted_entities},
        base.strata,
    )

    # When
    result = with_optional_acs_spine(
        base,
        _acs_frame(),
        puma_ladder=_test_puma_ladder(),
        geography_seed=17,
        expected_congressional_district_vintage="119th_congress",
    )

    # Then: the donors keep their block, its tract, district and county, and
    # their 2023 county follows the tract; ACS rows get no block.
    household = result.table("household")
    donor = household[household[spine_column("household")].eq(ASEC_PUF_SPINE)]
    assert donor["block_geoid"].tolist() == blocks
    assert donor["cbsa_code"].tolist() == ["33860", "33860"]
    assert donor["tract_geoid"].tolist() == tracts
    assert donor["congressional_district_geoid"].tolist() == [101, 102]
    assert donor["county_fips"].tolist() == ["01001", "01001"]
    np.testing.assert_array_equal(
        donor[COUNTY_FIPS_2023_COLUMN], county_fips_2023_from_tracts(tracts)
    )
    acs = household[household[spine_column("household")].eq(ACS_2024_1YR_SPINE)]
    assert acs["block_geoid"].isna().all()
    assert acs["county_fips"].tolist() == ["01001"]


def _single_puma_ladder(
    puma: str, tracts: list[str], counties: list[str], district: int
) -> UsPumaLadder:
    """A one-PUMA ladder whose tracts and counties are the given donors'."""

    county_values, county_populations = np.unique(
        np.asarray(counties, dtype=np.int64), return_counts=True
    )
    return UsPumaLadder(
        puma=np.asarray([int(puma)]),
        puma_population=np.asarray([2.0]),
        cd_overlap_puma=np.asarray([int(puma)]),
        cd_overlap_cd=np.asarray([district]),
        cd_overlap_population=np.asarray([2.0]),
        county_overlap_puma=np.full(len(county_values), int(puma)),
        county_overlap_county=county_values,
        county_overlap_population=county_populations.astype(float),
        tract_overlap_puma=np.full(len(tracts), int(puma)),
        tract_overlap_tract=np.asarray(tracts, dtype=np.int64),
        tract_overlap_population=np.ones(len(tracts)),
        metadata=_test_puma_ladder().metadata,
    )


@pytest.mark.parametrize("carry_county_2023", [False, True])
@pytest.mark.parametrize(
    ("puma", "tracts", "counties"),
    [
        ("0100101", ["01001000100", "01003000100"], ["01001", "01003"]),
        ("0920301", ["09013890203", "09013890202"], ["09013", "09013"]),
    ],
    ids=["non_ct_mixed_county", "tolland_planning_region_split"],
)
def test__given_preserved_donors__then_2023_county_follows_each_tract(
    puma: str, tracts: list[str], counties: list[str], carry_county_2023: bool
) -> None:
    state = int(puma[:2])
    district = state * 100 + 1
    ladder = _single_puma_ladder(puma, tracts, counties, district)
    expected = county_fips_2023_from_tracts(tracts)
    base = _assigned_geography_base_frame(
        state_fips=state,
        tracts=tracts,
        congressional_districts=[district, district + 1],
        counties=counties,
        calibration_counties=expected.tolist() if carry_county_2023 else None,
    )
    if state == 9:
        # Read the pinned packaged CSV through its hash-checked loader. The
        # same legacy Tolland county spans two 2023 planning regions.
        crosswalk = load_ct_planning_region_by_tract()
        assert crosswalk["09013890203"] == "09150"
        assert crosswalk[tracts[0]] != crosswalk[tracts[1]]
        assert expected.tolist() == [crosswalk[tract] for tract in tracts]

    result = with_optional_acs_spine(
        base,
        _acs_frame(state_fips=state, puma=puma),
        puma_ladder=ladder,
        geography_seed=1,
        expected_congressional_district_vintage="119th_congress",
    )

    household = result.table("household")
    donor = household[household[spine_column("household")].eq(ASEC_PUF_SPINE)]
    assert donor["puma"].tolist() == [puma, puma]
    assert donor["tract_geoid"].tolist() == tracts
    assert donor["county_fips"].tolist() == counties
    assert donor["congressional_district_geoid"].tolist() == [district, district + 1]
    np.testing.assert_array_equal(donor[COUNTY_FIPS_2023_COLUMN], expected)
    if state != 9:
        assert donor[COUNTY_FIPS_2023_COLUMN].tolist() == counties
    acs = household[household[spine_column("household")].eq(ACS_2024_1YR_SPINE)]
    assert acs["tract_geoid"].isna().all()


def test__given_integer_donor_tracts__then_2023_county_still_follows_each_tract() -> (
    None
):
    # Integer tract GEOIDs become floats once pooled beside tractless ACS
    # rows; the 2023 county must still come from each validated tract,
    # including Tolland's split across two planning regions.
    puma = "0920301"
    tracts = ["09013890203", "09013890202"]
    counties = ["09013", "09013"]
    district = 901
    base = _assigned_geography_base_frame(
        state_fips=9,
        tracts=[int(tract) for tract in tracts],
        congressional_districts=[district, district + 1],
        counties=counties,
    )

    result = with_optional_acs_spine(
        base,
        _acs_frame(state_fips=9, puma=puma),
        puma_ladder=_single_puma_ladder(puma, tracts, counties, district),
        geography_seed=1,
        expected_congressional_district_vintage="119th_congress",
    )

    household = result.table("household")
    donor = household[household[spine_column("household")].eq(ASEC_PUF_SPINE)]
    assert donor[COUNTY_FIPS_2023_COLUMN].tolist() == ["09150", "09110"]


def test__given_partial_donor_assigned_geography_columns__then_pool_fails() -> None:
    base = _assigned_geography_base_frame(
        drop_columns=["congressional_district_geoid", "county_fips"],
    )

    with pytest.raises(ValueError, match="partial assigned-geography"):
        with_optional_acs_spine(
            base,
            _acs_frame(),
            puma_ladder=_test_puma_ladder(),
            expected_congressional_district_vintage="119th_congress",
        )


def test__given_partially_empty_donor_assigned_geography__then_pool_fails() -> None:
    base = _assigned_geography_base_frame(
        tracts=["01001000100", ""],
    )

    with pytest.raises(ValueError, match="partially assigned geography"):
        with_optional_acs_spine(
            base,
            _acs_frame(),
            puma_ladder=_test_puma_ladder(),
            expected_congressional_district_vintage="119th_congress",
        )


def test__given_donor_tract_absent_from_ladder__then_pool_fails() -> None:
    base = _assigned_geography_base_frame(
        tracts=["01001000100", "01005000100"],
    )

    with pytest.raises(ValueError, match="absent from the US PUMA ladder"):
        with_optional_acs_spine(
            base,
            _acs_frame(),
            puma_ladder=_test_puma_ladder(),
            expected_congressional_district_vintage="119th_congress",
        )


def test__given_acs__then_the_base_is_unchanged_and_the_acs_tables_are_emptied() -> (
    None
):
    """The join takes the ACS frame over: it empties each ACS table once its
    pooled table is built, so the input is not held beside the output."""

    # Given
    base = _base_frame()
    acs = _acs_frame()
    base_digest = _frame_digest(base)

    # When
    with_optional_acs_spine(base, acs)

    # Then
    assert _frame_digest(base) == base_digest
    assert {entity: list(acs.table(entity).columns) for entity in acs.entities} == {
        entity: [] for entity in acs.entities
    }


def test__given_calibrated_base_and_design_acs__then_pool_is_importance_weighted() -> (
    None
):
    base = _base_frame(weight_kind=WeightKind.CALIBRATED)
    acs = _acs_frame(weight_kind=WeightKind.DESIGN)
    # Read before the join, which takes the ACS frame over.
    assert acs.weights_for("household").kind is WeightKind.DESIGN

    result = with_optional_acs_spine(base, acs)

    assert result.weights_for("household").kind is WeightKind.IMPORTANCE
    assert base.weights_for("household").kind is WeightKind.CALIBRATED


def test__given_nullable_existing_spine__then_every_base_row_is_tagged() -> None:
    # Given
    original = _base_frame(support_metadata=False)
    tables = {entity: original.table(entity).copy() for entity in original.entities}
    tables["person"][spine_column("person")] = pd.Series(
        [ASEC_PUF_SPINE, pd.NA, ASEC_PUF_SPINE],
        dtype="string",
    )
    base = Frame(
        tables,
        original.schema,
        {"household": original.weights_for("household")},
        original.strata,
    )

    # When
    result = with_optional_acs_spine(base, _acs_frame())

    # Then
    assert result.table("person")[spine_column("person")].iloc[:3].tolist() == [
        ASEC_PUF_SPINE,
        ASEC_PUF_SPINE,
        ASEC_PUF_SPINE,
    ]
    assert pd.isna(base.table("person")[spine_column("person")].iloc[1])


def test__given_acs__then_every_entity_is_tagged_and_links_remain_valid() -> None:
    # Given
    base = _base_frame()
    acs = _acs_frame()

    # When
    result = with_optional_acs_spine(base, acs)

    # Then
    for entity in result.entities:
        assert set(result.table(entity)[spine_column(entity)]) == {
            ASEC_PUF_SPINE,
            ACS_2024_1YR_SPINE,
        }

    acs_people = result.table("person")[
        result.table("person")[spine_column("person")] == ACS_2024_1YR_SPINE
    ]
    assert acs_people["person_id"].tolist() == [4, 5]
    assert result.strata.iloc[-2:].tolist() == [
        ACS_2024_1YR_SPINE,
        ACS_2024_1YR_SPINE,
    ]
    for group in US_SCHEMA.group_entities:
        acs_group_ids = set(
            result.table(group).loc[
                result.table(group)[spine_column(group)] == ACS_2024_1YR_SPINE,
                US_SCHEMA.id_column(group),
            ]
        )
        assert set(acs_people[US_SCHEMA.membership_column(group)]) == acs_group_ids


def test__given_disjoint_lower_acs_ids__then_group_rows_and_weights_sort_together() -> (
    None
):
    # Given
    base = _base_frame(support_metadata=False)
    acs = _shift_frame_ids(_acs_frame(), -100_000)

    # When
    result = with_optional_acs_spine(base, acs)

    # Then
    household = result.table("household")
    assert household[spine_column("household")].tolist() == [
        ACS_2024_1YR_SPINE,
        ASEC_PUF_SPINE,
        ASEC_PUF_SPINE,
    ]
    assert result.weights_for("household").values.tolist() == pytest.approx(
        [200.0, 50.0, 150.0]
    )


def test__given_source_specific_columns__then_other_spine_receives_missing_values() -> (
    None
):
    # Given
    base = _base_frame()
    acs = _acs_frame()

    # When
    result = with_optional_acs_spine(base, acs)

    # Then
    person = result.table("person")
    base_people = person[person[spine_column("person")] == ASEC_PUF_SPINE]
    acs_people = person[person[spine_column("person")] == ACS_2024_1YR_SPINE]
    assert base_people["acs_only_income"].isna().all()
    assert acs_people["base_only_income"].isna().all()
    assert not base_people["acs_only_income"].eq(0).any()
    assert not acs_people["base_only_income"].eq(0).any()


def test__given_supported_base__then_acs_support_provenance_uses_source_ids() -> None:
    # Given
    base = _base_frame(support_metadata=True)
    acs = _acs_frame(support_metadata=True)
    original_acs_ids = {
        entity: acs.table(entity)[US_SCHEMA.entity_id_column(entity)].tolist()
        for entity in acs.entities
    }

    # When
    result = with_optional_acs_spine(base, acs)

    # Then
    for entity in result.entities:
        table = result.table(entity)
        acs_rows = table[table[spine_column(entity)] == ACS_2024_1YR_SPINE]
        assert (
            acs_rows[support_source_id_column(entity)].tolist()
            == original_acs_ids[entity]
        )
        assert set(acs_rows[support_channel_column(entity)]) == {ACS_2024_1YR_SPINE}
        assert set(acs_rows[support_clone_index_column(entity)]) == {0}


def test__given_conflicting_acs_support_metadata__then_validation_fails() -> None:
    # Given
    base = _base_frame(support_metadata=True)
    acs = _acs_frame(conflicting_support_metadata=True)
    original_source_ids = acs.table("person")[support_source_id_column("person")].copy()

    # When / Then
    with pytest.raises(ValueError, match="ACS support metadata conflicts"):
        with_optional_acs_spine(base, acs)
    pd.testing.assert_series_equal(
        acs.table("person")[support_source_id_column("person")],
        original_source_ids,
    )


@pytest.mark.parametrize(
    "acs_share,expected_base_mass,expected_acs_mass",
    [
        (DEFAULT_ACS_SHARE, 200.0, 200.0),
        (QUARTER_ACS_SHARE, 300.0, 100.0),
    ],
)
def test__given_acs_share__then_original_mass_is_allocated_and_recorded(
    acs_share: float,
    expected_base_mass: float,
    expected_acs_mass: float,
) -> None:
    # Given
    base = _base_frame()
    acs = _acs_frame()

    # When
    result = with_optional_acs_spine(base, acs, acs_share=acs_share)

    # Then
    household = result.table("household")
    weights = pd.Series(result.weights_for("household").values, index=household.index)
    base_mask = household[spine_column("household")] == ASEC_PUF_SPINE
    acs_mask = household[spine_column("household")] == ACS_2024_1YR_SPINE
    assert result.weights_for("household").total == pytest.approx(BASE_HOUSEHOLD_MASS)
    assert weights.loc[base_mask].sum() == pytest.approx(expected_base_mass)
    assert weights.loc[acs_mask].sum() == pytest.approx(expected_acs_mass)
    assert len(result.mass_log) == 2
    assert result.mass_log[0].new_total == pytest.approx(expected_base_mass)
    assert result.mass_log[1].new_total == pytest.approx(expected_acs_mass)
    assert "ASEC-by-PUF" in result.mass_log[0].reason
    assert "ACS" in result.mass_log[1].reason


def test__given_adversarial_weights__then_household_mass_is_exact() -> None:
    # Given
    rng = np.random.default_rng(2024)
    base = _one_person_household_frame(
        rng.uniform(100_000_000.0, 1_000_000_000_000.0, 4_097)
    )
    acs = _one_person_household_frame(rng.uniform(1.0, 1_000_000.0, 4_093))
    original_mass = base.weights_for("household").total

    # When
    result = with_optional_acs_spine(base, acs)

    # Then
    assert result.weights_for("household").total == original_mass


def test__given_rounding_boundary_weights__then_pool_assembly_succeeds() -> None:
    # Given
    base = _one_person_household_frame(
        np.asarray(
            [
                float.fromhex("0x1.1b6fc8a1fb5d7p+16"),
                float.fromhex("0x1.5fd6d9b527953p+13"),
            ]
        )
    )
    acs = _one_person_household_frame(
        np.asarray(
            [
                float.fromhex("0x1.d3e48ce1ae317p+15"),
                float.fromhex("0x1.8a6db6475255fp+14"),
            ]
        )
    )
    original_mass = base.weights_for("household").total

    # When
    result = with_optional_acs_spine(base, acs)

    # Then
    assert result.weights_for("household").total == original_mass


def test__given_representative_wide_frames__then_peak_memory_is_bounded() -> None:
    """The join adds at most 1.25 times the pooled tables' bytes to the
    process's memory, on Linux and macOS: it builds each pooled column once
    and empties each ACS table once its pooled table is built.

    Two readings of two joins of the same tables. The growth of the peak
    resident memory (``ru_maxrss``) can read low: making the inputs already
    raised that peak, and on Linux a new process starts at its parent's. The
    second join's traced allocations have neither problem, so they get no
    allowance."""

    # Given
    test_file = str(Path(__file__).resolve())
    benchmark = f"""
import json
import resource
import runpy
import sys

import numpy as np

from test_support.microcosm_build.traced_memory import traced_peak_bytes

namespace = runpy.run_path({test_file!r})
make_frame = namespace["_one_person_household_frame"]
combine = namespace["with_optional_acs_spine"]
estimate = namespace["estimate_optional_acs_pool_peak_bytes"]
rows = {MEMORY_BENCHMARK_ROWS}
columns = {MEMORY_BENCHMARK_COLUMNS_PER_SPINE}

base = make_frame(
    np.full(rows, 100.0),
    extra_prefix="base_only",
    n_extra_columns=columns,
)

def make_acs():
    return make_frame(
        np.full(rows, 50.0),
        extra_prefix="acs_only",
        n_extra_columns=columns,
    )

acs = make_acs()
input_bytes = sum(
    int(frame.table(entity).memory_usage(index=True, deep=True).sum())
    for frame in (base, acs)
    for entity in frame.entities
)

def peak_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)

before = peak_bytes()
estimated_peak_bytes = estimate(base, acs)
result = combine(base, acs)
after = peak_bytes()
pooled_bytes = sum(
    int(result.table(entity).memory_usage(index=True, deep=True).sum())
    for entity in result.entities
)
n_person = result.n("person")
del result
# The first join took its ACS frame over, so the second gets a new one.
traced_bytes, _ = traced_peak_bytes(combine, base, make_acs())
print(json.dumps({{
    "input_bytes": input_bytes,
    "pooled_bytes": pooled_bytes,
    "estimated_peak_bytes": estimated_peak_bytes,
    "peak_growth_bytes": max(0, after - before),
    "traced_bytes": traced_bytes,
    "n_person": n_person,
}}))
"""

    # When
    completed = subprocess.run(
        [sys.executable, "-c", benchmark],
        check=True,
        capture_output=True,
        text=True,
        # The module imports ``test_support``, found from the repository root.
        cwd=paths_for("microcosm-build").repository,
    )
    measurement = json.loads(completed.stdout.strip().splitlines()[-1])

    # Then
    assert measurement["n_person"] == 2 * MEMORY_BENCHMARK_ROWS
    assert measurement["traced_bytes"] <= (
        MEMORY_POOLED_TABLE_MULTIPLE * measurement["pooled_bytes"]
    ), measurement
    assert measurement["peak_growth_bytes"] <= (
        MEMORY_POOLED_TABLE_MULTIPLE * measurement["pooled_bytes"]
        + MEMORY_FIXED_ALLOWANCE_BYTES
    ), measurement
    assert measurement["peak_growth_bytes"] <= measurement["estimated_peak_bytes"]
    assert measurement["estimated_peak_bytes"] <= DEFAULT_ACS_POOL_PEAK_LIMIT_BYTES


def test__given_peak_estimate_above_limit__then_assembly_fails_before_copying() -> None:
    # Given
    base = _base_frame()
    acs = _acs_frame()
    estimated = estimate_optional_acs_pool_peak_bytes(base, acs)
    base_digest = _frame_digest(base)
    acs_digest = _frame_digest(acs)

    # When / Then
    with pytest.raises(MemoryError, match="estimated to require"):
        with_optional_acs_spine(base, acs, max_peak_bytes=estimated - 1)
    assert _frame_digest(base) == base_digest
    assert _frame_digest(acs) == acs_digest


def test__given_dropped_base_person_columns__then_the_pool_leaves_them_out() -> None:
    """microcosm#297 review: the pool, not its caller, projects a base-only
    column away, so the base is never copied without it."""

    # Given
    base = _base_frame()
    acs = _acs_frame()
    acs_people = acs.n("person")
    base_digest = _frame_digest(base)

    # When
    result = with_optional_acs_spine(
        base, acs, dropped_base_person_columns=["base_only_income"]
    )

    # Then
    person = result.table("person")
    assert "base_only_income" not in person
    assert person["acs_only_income"].isna().sum() == base.n("person")
    assert len(person) == base.n("person") + acs_people
    assert result.weights_for("household").total == pytest.approx(BASE_HOUSEHOLD_MASS)
    assert _frame_digest(base) == base_digest
    assert "base_only_income" in base.table("person")


def test__given_dropped_base_person_columns__then_the_preflight_budgets_the_output() -> (
    None
):
    """The estimate counts the inputs as received and an output without the
    dropped column, and the preflight inside the pool uses that estimate."""

    # Given
    base = _base_frame()
    acs = _acs_frame()
    dropped = ["base_only_income"]

    # When
    kept = estimate_optional_acs_pool_peak_bytes(base, acs)
    projected = estimate_optional_acs_pool_peak_bytes(
        base, acs, dropped_base_person_columns=dropped
    )

    # Then: one output copy of a float column over every pooled row.
    rows = base.n("person") + acs.n("person")
    assert kept - projected == 8 * rows
    with pytest.raises(MemoryError, match="estimated to require"):
        with_optional_acs_spine(
            base,
            acs,
            max_peak_bytes=projected - 1,
            dropped_base_person_columns=dropped,
        )
    with_optional_acs_spine(
        base, acs, max_peak_bytes=projected, dropped_base_person_columns=dropped
    )


def test__given_assigned_geography__then_the_preflight_budgets_a_household_copy() -> (
    None
):
    """Assigning geography replaces the pooled household table, so a join
    that assigns it needs more than the estimate, which counts a join without
    geography."""

    # Given
    options = {
        "puma_ladder": _test_puma_ladder(),
        "geography_seed": 17,
        "expected_congressional_district_vintage": "119th_congress",
    }
    without_geography = estimate_optional_acs_pool_peak_bytes(
        _base_frame(), _acs_frame()
    )

    # When / Then
    with pytest.raises(MemoryError, match="estimated to require"):
        with_optional_acs_spine(
            _base_frame(), _acs_frame(), max_peak_bytes=without_geography, **options
        )
    with_optional_acs_spine(
        _base_frame(), _acs_frame(), max_peak_bytes=2 * without_geography, **options
    )


def _with_household_numbers(frame: Frame, count: int) -> Frame:
    """``frame`` with ``count`` number columns added to its household table,
    so that their 8 bytes a row dominate the table's size. The columns are
    added as one block, so the table holds a few blocks, as a table the
    ``Frame`` constructor copies does."""

    household = frame.table("household")
    numbers = pd.DataFrame(
        {
            f"household_number_{position}": np.arange(len(household), dtype=np.float64)
            for position in range(count)
        },
        index=household.index,
    )
    return frame.replace_tables(household=pd.concat([household, numbers], axis=1))


def test__given_a_puma_ladder__then_the_preflight_budgets_two_household_tables() -> (
    None
):
    """The PUMA ladder copies the pooled household table, and pandas merges
    that copy's one-column blocks into one block per type, so a join that
    assigns geography from the ladder holds two household tables beside the
    pooled tables for a moment."""

    # Given
    def base() -> Frame:
        return _with_household_numbers(_base_frame(), 200)

    def acs() -> Frame:
        return _with_household_numbers(_acs_frame(), 200)

    options = {
        "puma_ladder": _test_puma_ladder(),
        "geography_seed": 17,
        "expected_congressional_district_vintage": "119th_congress",
    }
    without_geography = estimate_optional_acs_pool_peak_bytes(base(), acs())
    household_bytes = int(
        with_optional_acs_spine(base(), acs())
        .table("household")
        .memory_usage(index=True, deep=True)
        .sum()
    )

    # When / Then
    with pytest.raises(MemoryError, match="estimated to require"):
        with_optional_acs_spine(
            base(),
            acs(),
            max_peak_bytes=without_geography + household_bytes * 3 // 2,
            **options,
        )
    with_optional_acs_spine(
        base(),
        acs(),
        max_peak_bytes=without_geography + household_bytes * 5 // 2,
        **options,
    )


def test__given_a_wide_household_table__then_the_puma_ladder_warns_of_no_fragmentation() -> (
    None
):
    """The pooled household table holds one block per column, so adding the
    ladder's anchor column to a table of more than 100 columns would raise
    pandas' "highly fragmented" warning; the pool silences it, as the frame
    library's other writes to such tables do."""

    # Given
    base = _with_household_numbers(_base_frame(), 200)
    acs = _with_household_numbers(_acs_frame(), 200)

    # When
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with_optional_acs_spine(
            base,
            acs,
            puma_ladder=_test_puma_ladder(),
            geography_seed=17,
            expected_congressional_district_vintage="119th_congress",
        )

    # Then
    assert not [
        warning for warning in caught if "highly fragmented" in str(warning.message)
    ]


@pytest.mark.parametrize(
    ("columns", "match"),
    [
        (["not_a_column"], "does not carry"),
        (["acs_only_income"], "does not carry"),
        (["person_id"], "a column the pool needs"),
        (["base_only_income", "base_only_income"], "repeats a name"),
        ("base_only_income", "sequence of names"),
    ],
)
def test__given_an_unusable_dropped_column__then_the_pool_refuses(
    columns, match
) -> None:
    base = _base_frame()
    acs = _acs_frame()
    with pytest.raises((ValueError, TypeError), match=match):
        with_optional_acs_spine(base, acs, dropped_base_person_columns=columns)


def test__given_a_dropped_column_the_acs_carries__then_the_pool_refuses() -> None:
    base = _base_frame()
    acs = _acs_frame()
    shared = Frame(
        {
            entity: (
                acs.table(entity).assign(base_only_income=[1.0, 2.0])
                if entity == "person"
                else acs.table(entity)
            )
            for entity in acs.entities
        },
        US_SCHEMA,
        {"household": acs.weights_for("household")},
    )
    with pytest.raises(ValueError, match="which the ACS person table carries"):
        with_optional_acs_spine(
            base, shared, dropped_base_person_columns=["base_only_income"]
        )


def _mixed_type_frames() -> tuple[Frame, Frame]:
    """A base and an ACS frame with columns of each type the pool meets.

    Some columns are on both sides and some on one side only, one base person
    column is left out of the pool, the base carries support metadata the ACS
    frame lacks, and the ACS IDs lie below the base's, so the pool reorders
    its group tables.
    """

    base = _base_frame()
    base_tables = {entity: base.table(entity).copy() for entity in base.entities}
    base_tables["person"] = base_tables["person"].assign(
        age=np.asarray([30, 40, 50], dtype=np.int64),
        hours=np.asarray([40.0, 0.0, 20.5], dtype=np.float32),
        is_female=[True, False, True],
        label=pd.Series(["head", "spouse", "head"], dtype=object),
        relation=pd.Series(["a", "b", "c"], dtype="str"),
        tenure=pd.Categorical(["own", "rent", "own"], categories=["own", "rent"]),
        count=pd.array([1, None, 3], dtype="Int64"),
        base_flag=[True, False, False],
        base_count=np.asarray([7, 8, 9], dtype=np.int64),
        base_text=pd.Series(["x", "y", "z"], dtype="str"),
        base_maybe=pd.array([True, None, False], dtype="boolean"),
        dropped_income=[1.0, 2.0, 3.0],
    )
    base_tables["household"]["base_household_flag"] = [True, False]
    base = Frame(
        base_tables,
        US_SCHEMA,
        {"household": base.weights_for("household")},
        base.strata,
    )
    acs = _shift_frame_ids(_acs_frame(), -100_000)
    acs_tables = {entity: acs.table(entity).copy() for entity in acs.entities}
    acs_tables["person"] = acs_tables["person"].assign(
        age=np.asarray([61, 9], dtype=np.int64),
        hours=np.asarray([12.0, 0.0], dtype=np.float32),
        is_female=[False, True],
        label=pd.Series(["head", "child"], dtype=object),
        relation=pd.Series(["d", "e"], dtype="str"),
        tenure=pd.Categorical(["rent", "rent"], categories=["own", "rent"]),
        count=pd.array([None, 2], dtype="Int64"),
        acs_flag=[False, True],
        acs_count=np.asarray([4, 5], dtype=np.int32),
        acs_text=pd.Series(["p", "q"], dtype="str"),
        acs_tenure=pd.Categorical(["b", "a"]),
    )
    acs = Frame(
        acs_tables,
        US_SCHEMA,
        {"household": acs.weights_for("household")},
    )
    return base, acs


#: ``frame_contents_sha256`` of the mixed-type pool, without and with the
#: PUMA-ladder geography, measured before the pool built its tables one
#: column at a time (3.1 · 3).
_MIXED_TYPE_POOL_SHA256 = {
    "without_geography": (
        "4834074394d1059ef03e0b243d8a48b010b6d22ef1afb6d7b042e080bb69d033"
    ),
    "with_geography": (
        "3dd25a03634066f47fc08aad55389a98eb80bc9b718aea82d3b0e24f6fa610e0"
    ),
}


def test__given_mixed_column_types__then_the_pool_is_unchanged() -> None:
    # Given
    options = {
        "acs_share": QUARTER_ACS_SHARE,
        "dropped_base_person_columns": ["dropped_income"],
    }
    geography = {
        "puma_ladder": _test_puma_ladder(),
        "geography_seed": 17,
        "expected_congressional_district_vintage": "119th_congress",
    }

    # When
    without_geography = with_optional_acs_spine(*_mixed_type_frames(), **options)
    with_geography = with_optional_acs_spine(
        *_mixed_type_frames(), **options, **geography
    )

    # Then
    assert {
        "without_geography": frame_contents_sha256(without_geography),
        "with_geography": frame_contents_sha256(with_geography),
    } == _MIXED_TYPE_POOL_SHA256


@pytest.mark.parametrize("invalid_limit", [0, -1, 1.5, True, "30GB"])
def test__given_invalid_peak_limit__then_validation_fails(
    invalid_limit: object,
) -> None:
    # Given
    base = _base_frame()
    acs = _acs_frame()

    # When / Then
    with pytest.raises(ValueError, match="max_peak_bytes"):
        with_optional_acs_spine(base, acs, max_peak_bytes=invalid_limit)


@pytest.mark.parametrize(
    "invalid_share",
    [0.0, 1.0, -0.1, np.nan, np.inf, True, "half"],
)
def test__given_invalid_acs_share__then_validation_fails(invalid_share: object) -> None:
    # Given
    base = _base_frame()
    acs = _acs_frame()

    # When / Then
    with pytest.raises(ValueError, match="acs_share"):
        with_optional_acs_spine(base, acs, acs_share=invalid_share)


def test__given_non_us_frame__then_schema_validation_fails() -> None:
    # Given
    schema = EntitySchema(group_entities=("household",))
    non_us = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": [1],
                    "person_household_id": [1],
                }
            ),
            "household": pd.DataFrame({"household_id": [1]}),
        },
        schema,
        {"household": Weights(np.asarray([1.0]), WeightKind.DESIGN)},
    )

    # When / Then
    with pytest.raises(ValueError, match="US entity schema"):
        with_optional_acs_spine(non_us, _acs_frame())


def test__given_incoherent_donor_tract_county_pair__then_pool_fails() -> None:
    base = _assigned_geography_base_frame(
        tracts=["01001000100", "01001000100"],
        congressional_districts=[101, 102],
        counties=["01001", "01003"],
    )

    with pytest.raises(ValueError, match="tract's county prefix"):
        with_optional_acs_spine(
            base,
            _acs_frame(),
            puma_ladder=_test_puma_ladder(),
            expected_congressional_district_vintage="119th_congress",
        )


def test__preflight_validates_geography_before_transfer() -> None:
    from microcosm.build.us_runtime.base_pool import (
        preflight_pooled_ladder_geography,
    )

    ladder = _test_puma_ladder()
    good_base = _assigned_geography_base_frame().table("household")
    acs = _acs_frame().table("household")
    assert (
        preflight_pooled_ladder_geography(good_base, acs, ladder)
        == "preserved_assigned"
    )
    legacy = _base_frame().table("household")
    assert preflight_pooled_ladder_geography(legacy, acs, ladder) == "ladder_drawn"

    bad_tract = _assigned_geography_base_frame(
        tracts=["01001000100", "01005000100"],
    ).table("household")
    with pytest.raises(ValueError, match="absent from the US PUMA ladder"):
        preflight_pooled_ladder_geography(bad_tract, acs, ladder)

    unknown_puma = acs.copy()
    unknown_puma["puma"] = ["0999901"]
    with pytest.raises(ValueError, match="absent from the ladder"):
        preflight_pooled_ladder_geography(good_base, unknown_puma, ladder)


@pytest.mark.parametrize("column", ["parent_1_id", "parent_2_id"])
def test_overlapping_families_keep_parent_on_appended_spine(column):
    base = _base_frame()
    base = base.replace_tables(
        person=base.table("person").assign(**{column: [0, 1, 0]})
    )
    acs = _acs_frame()
    acs = acs.replace_tables(person=acs.table("person").assign(**{column: [0, 1]}))

    people = with_optional_acs_spine(base, acs).table("person")
    assert people["person_id"].tolist() == [1, 2, 3, 4, 5]
    assert people[column].tolist() == [0, 1, 0, 0, 4]
    assert people[support_source_id_column("person")].tolist() == [1, 2, 3, 1, 2]
