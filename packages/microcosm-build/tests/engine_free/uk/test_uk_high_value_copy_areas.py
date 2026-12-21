"""The high-value home support copies' own places and council tax (microcosm#931).

María's ruling of 2026-11-25: each copy the high-value home support stage
makes takes a place of its own, as another clone of its household would. The
stage splits the top value stratum, then gives each copy its own geography
key over its copy path, an area drawn from its draw inputs, which are its
parent's, its local authority, BRMA and fuel-relief flag, and, in Great
Britain, its council tax rescaled to its new authority's Band D. Its value
and every other column stay its parent's.

The frames are test_support's toy households on the toy conditioned
supports, at K = 1 and K = 3: keyed and cloned by the spine's own steps,
placed by the packaged G2, G3, G5 and G4, copied by the support channel's
stand-in and re-placed by the packaged SPI-copy area stage. Every household
is an owner with an invented value, council tax and reduction, each the same
for a household's clones and copies. The stage runs with a lower stratum and
three copies so that every region is split, a stand-in for the rules engine
and the invented Band D of the toy authorities.

They hold:

- each copy's key is its own, over its copy path with the high-value step,
  and a root keeps its key;
- each copy's area is an area of its parent's draw cell with mass in the
  weight it samples by, and its local authority, BRMA and flag are its
  area's;
- every root and every column but the rewritten ones keep their values;
- each Great Britain copy that changed authority takes its parent's bill,
  rebate and reduction times the Band D ratio, one rounding of the exact
  product, and every other copy keeps them bit for bit;
- Northern Ireland's copies take one engine call over their households;
- clone 0's copies keep their keys, places and council tax as K grows;
- the evidence counts distinct sources, rounded, and prints no key or code;
- a path with a later copy step is refused by name.
"""

from __future__ import annotations

import functools
import json
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.source_lineage import copy_paths
from microcosm.build.uk_runtime import copy_id_table
from microcosm.build.uk_runtime import high_value_home_support as hv
from microcosm.build.uk_runtime.area_home_values import (
    CELLS_RESOURCE,
    KNOTS_RESOURCE,
    home_value_band_available,
    home_value_keys,
    localise_area_home_values,
)
from microcosm.build.uk_runtime.atomic_area_support import IDENTITY_COLUMN
from microcosm.build.uk_runtime.atomic_household_identity import household_draw_key
from microcosm.build.uk_runtime.geographic_clones import ladder_clone_index_column
from microcosm.build.uk_runtime.geographic_identity import (
    GEOGRAPHIC_IDENTITY_SOURCE,
    frs_vintages_by_source_year,
)
from microcosm.build.uk_runtime.household_lineage import (
    HIGH_VALUE_SUPPORT_COPY_COLUMN,
    HIGH_VALUE_SUPPORT_INDEX_COLUMN,
    UK_COPY_LINEAGE,
)
from microcosm.build.uk_runtime.national_frame import (
    uk_household_weight_kind,
    uk_national_frame,
    uk_time_period,
)
from microcosm.build.uk_runtime.property_localisation import (
    RANK_BASIS_COLUMN,
    SLICE_POINT_COLUMN,
)
from microcosm.build.uk_runtime.receipt_counts import UK_WITHHELD, rounded_count
from microcosm.build.uk_runtime.regional_uprating import (
    UK_REGIONAL_LAND_VALUES_RESOURCE,
    regional_reference_factors,
    uprate_household_property_by_region,
)
from microcosm.build.uk_runtime.spine_council_tax import (
    relocalise_uk_council_tax,
    uk_council_tax_references,
)
from microcosm.build.uk_runtime.spine_geography import (
    HIGH_VALUE_SUPPORT_BRANCH,
    UKAreaBRMAStageTransform,
    UKAtomicAreaAssignStageTransform,
    UKLocalAuthorityStageTransform,
    UKRFDRStageTransform,
    UKSPICopyAreasStageTransform,
    load_committed_brma_counts,
    load_committed_brma_layer,
    load_committed_rfdr_layer,
    uk_area_brmas,
    uk_local_authorities,
    uk_rfdr_flags,
)
from microcosm.frame import Frame
from test_support.microcosm_build.uk_area_home_values import (
    toy_area_home_values_resources,
)
from test_support.microcosm_build.uk_conditioned_support_fixtures import (
    NI,
    TOY_HOUSEHOLDS,
    invented_copy_picks,
    toy_conditioned_support_payloads,
    toy_conditioned_supports,
    toy_spine_frame,
    with_invented_support_channel,
)
from test_support.microcosm_build.uk_council_tax_fixtures import (
    invented_band_d,
    toy_area_draw_definition,
)
from test_support.microcosm_build.uk_sub_pool_engine import SubPoolByOwnMaterialize

_CLONE = ladder_clone_index_column("household")
_REDUCTION = "council_tax_benefit_reported"
_LHA_CATEGORIES = ("A", "B", "C", "D", "E")
_STRATUM = 0.5
_COPIES = 3
#: The columns the stage rewrites on a copy, and the ids and lineage it mints.
_REWRITTEN = set(hv.UK_HIGH_VALUE_SUPPORT_REWRITES)
_MINTED = {
    "household_id",
    HIGH_VALUE_SUPPORT_COPY_COLUMN,
    HIGH_VALUE_SUPPORT_INDEX_COLUMN,
    hv.HIGH_VALUE_SUPPORT_COPIES_COLUMN,
}


class _Engine(SubPoolByOwnMaterialize):
    """A stand-in for the UK rules engine that keeps every call; each benefit
    unit's ``LHA_category`` is invented from its own id, modulo five."""

    def __init__(self) -> None:
        self.country = "uk"
        self.calls: list[tuple[Frame, tuple[str, ...], str]] = []

    def materialize(self, frame, variables, period):
        self.calls.append((frame, tuple(variables), str(period)))
        ids = frame.table("benunit")["benunit_id"].to_numpy(dtype=np.int64)
        return {
            "LHA_category": np.asarray(
                [_LHA_CATEGORIES[int(i) % 5] for i in ids], dtype=object
            )
        }


@functools.cache
def _stages() -> dict:
    return {stage.stage: stage for stage in load_country_spec("uk").sources.stages}


def _rebuilt(frame: Frame, household: pd.DataFrame, person: pd.DataFrame) -> Frame:
    return uk_national_frame(
        person=person,
        benunit=frame.table("benunit"),
        household=household,
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=frame.weights_for("household").values,
        mass_log=frame.mass_log,
    )


def _owners(frame: Frame) -> Frame:
    """Every household an owner, with an invented value, council tax and
    reduction by its source alone, so a household's clones and copies hold
    the same; the rebate equals the reduction its first person carries."""

    household = frame.table("household").copy()
    person = frame.table("person").copy()
    sources = household["source_household_id"].to_numpy(dtype=np.int64)
    household["tenure_type"] = pd.array(
        ["OWNED_OUTRIGHT"] * len(household), dtype="string"
    )
    household["main_residence_value"] = 150_000.0 + 12_500.0 * sources
    bill = np.round(1_000.0 + 37.25 * sources, 2)
    reduction = np.where(sources % 3 == 0, np.round(0.25 * bill, 2), 0.0)
    household["council_tax"] = bill.astype(np.float64)
    household["council_tax_rebate"] = reduction.astype(np.float64)
    first = ~person["person_household_id"].duplicated().to_numpy(dtype=bool)
    by_household = pd.Series(reduction, index=household["household_id"].to_numpy())
    carried = person["person_household_id"].map(by_household).to_numpy(dtype=float)
    person[_REDUCTION] = np.where(first, carried, 0.0).astype(np.float64)
    return _rebuilt(frame, household, person)


@functools.cache
def _spine(clones: int) -> Frame:
    """The toy households at the high-value stage's place, at ``clones``."""

    stages, payloads = _stages(), toy_conditioned_support_payloads()
    frame = toy_spine_frame(clones=clones, households=TOY_HOUSEHOLDS)
    for transform in (
        UKAtomicAreaAssignStageTransform(
            stage=stages["atomic_area_assign"], supports=payloads
        ),
        UKLocalAuthorityStageTransform(stage=stages["local_authority"]),
        UKRFDRStageTransform(stage=stages["rfdr"], supports=payloads),
        UKAreaBRMAStageTransform(stage=stages["area_brma"], engine=_Engine()),
    ):
        frame = transform(frame)
    frame = with_invented_support_channel(frame, invented_copy_picks)
    frame = UKSPICopyAreasStageTransform(
        stage=stages["spi_copy_areas"], engine=_Engine(), supports=payloads
    )(frame)
    return _owners(frame)


#: The grid and the cap of the invented knots.
_GRID = (0.0, 0.5, 1.0)
_CAP = 2_000_000.0
#: An invented regional reference: one mean price for every region the toy
#: households live in.
_REGIONAL = {
    "values": [
        {"region": region, "avg_house_price": 240_000.0 + 15_000.0 * index}
        for index, region in enumerate(
            sorted({str(household.region) for household in TOY_HOUSEHOLDS})
        )
    ]
}


def _seats(codes) -> dict[str, list[float]]:
    """Invented knots for ``codes``: each constituency's own three, rising
    with its place in the sorted codes, so no two constituencies hold the
    same value at one point."""

    return {
        code: [
            90_000.0 + 7_000.0 * index,
            210_000.0 + 11_000.0 * index,
            640_000.0 + 23_000.0 * index,
        ]
        for index, code in enumerate(sorted(codes))
    }


def _toy_constituencies() -> list[str]:
    """Every England and Wales constituency a toy household or one of its
    copies can be placed in: those of the toy conditioned supports."""

    codes: set[str] = set()
    for support in toy_conditioned_supports().values():
        codes |= {str(code) for code in support.arrays["constituency_code"].tolist()}
    return sorted(code for code in codes if code[:1] in ("E", "W"))


@functools.cache
def _home_values():
    return toy_area_home_values_resources(
        _seats(_toy_constituencies()), _REGIONAL, grid=_GRID, cap=_CAP
    )


def _support(frame: Frame, engine: object | None = None):
    brma_layer, brma_sha = load_committed_brma_layer()
    counts, counts_sha = load_committed_brma_counts()
    rfdr_layer, rfdr_sha = load_committed_rfdr_layer()
    return hv.support_uk_high_value_homes(
        frame,
        definition=toy_area_draw_definition(),
        supports=toy_conditioned_supports(),
        engine=_Engine() if engine is None else engine,
        brma_layer=brma_layer,
        brma_layer_sha256=brma_sha,
        count_resource=counts,
        count_resource_sha256=counts_sha,
        rfdr_layer=rfdr_layer,
        rfdr_layer_sha256=rfdr_sha,
        band_d=invented_band_d(),
        home_values=_home_values(),
        stratum_lower=_STRATUM,
        copies=_COPIES,
    )


@functools.cache
def _run(clones: int):
    engine = _Engine()
    return _support(_spine(clones), engine), engine


@functools.cache
def _localised_spine(clones: int) -> Frame:
    """The toy owners as the WAS stage and the regional uprating leave them:
    each England and Wales owner's home read off its constituency's invented
    knots, the draw and the point kept beside it, and a property total that
    holds the home and an invented part by its source."""

    frame = _spine(clones)
    household = frame.table("household").copy()
    weights = np.asarray(frame.weights_for("household").values, dtype=np.float64)
    drawn = household["main_residence_value"].to_numpy(dtype=np.float64)
    result = localise_area_home_values(
        household, weights, drawn, resources=_home_values()
    )
    sources = household["source_household_id"].to_numpy(dtype=np.int64)
    household["main_residence_value"] = result.value
    household[RANK_BASIS_COLUMN] = result.rank_basis
    household[SLICE_POINT_COLUMN] = result.slice_point
    household["property_wealth"] = result.value + 20_000.0 + 1_250.0 * sources
    household = uprate_household_property_by_region(
        household, _REGIONAL, denominator_column=RANK_BASIS_COLUMN
    )
    return _rebuilt(frame, household, frame.table("person"))


@functools.cache
def _localised_run(clones: int):
    return _support(_localised_spine(clones))


@functools.cache
def _split(clones: int):
    return hv.split_high_value_support_households(
        _spine(clones), stratum_lower=_STRATUM, copies=_COPIES
    )


def _copies(household: pd.DataFrame) -> np.ndarray:
    return household[HIGH_VALUE_SUPPORT_COPY_COLUMN].to_numpy(dtype=bool)


def _parents(household: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    """The immediate parent of each household at ``rows``, in their order."""

    by_id = household.set_index("household_id", drop=False)
    ids = household.loc[rows, "household_id"].to_numpy(dtype=np.int64)
    return by_id.loc[copy_id_table.parent(ids, hv.HIGH_VALUE_SUPPORT_COPY_ID_FIELD)]


def _bits(values) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=np.float64).view(np.int64)


@pytest.mark.parametrize("clones", [1, 3])
def test_every_region_is_split_and_northern_ireland_has_copies(clones) -> None:
    household = _run(clones)[0].frame.table("household")
    copies = _copies(household)
    regions = set(household.loc[copies, "region"])
    assert regions == set(household["region"])
    assert (household.loc[copies, "atomic_area_system"] == NI).any()


@pytest.mark.parametrize("clones", [1, 3])
def test_each_copy_takes_a_key_of_its_own_over_its_copy_path(clones) -> None:
    household = _run(clones)[0].frame.table("household")
    split = _split(clones).frame.table("household")
    copies = _copies(household)
    keys = household[IDENTITY_COLUMN]
    assert keys.is_unique
    # A root and every household left whole keep their keys.
    assert (keys[~copies] == split.loc[~copies, IDENTITY_COLUMN]).all()
    parents = _parents(household, copies)
    assert (keys[copies].to_numpy() != parents[IDENTITY_COLUMN].to_numpy()).all()
    sources, paths = copy_paths(household, UK_COPY_LINEAGE)
    vintages = frs_vintages_by_source_year()
    years = household["source_year"].to_numpy(dtype=np.int64)
    for row in np.flatnonzero(copies).tolist():
        assert dict(paths[row]).get(HIGH_VALUE_SUPPORT_BRANCH, 0) > 0
        assert keys.iloc[row] == household_draw_key(
            source=GEOGRAPHIC_IDENTITY_SOURCE,
            source_vintage=vintages[int(years[row])],
            source_household_id=int(sources[row]),
            clone_path=paths[row],
        )


@pytest.mark.parametrize("clones", [1, 3])
def test_each_copy_is_drawn_in_its_parents_cell_and_takes_its_areas_lookups(
    clones,
) -> None:
    result, _ = _run(clones)
    household = result.frame.table("household")
    copies = _copies(household)
    # The draw-cell guard: every Great Britain row's area is an area of the
    # cell its draw inputs give it, with mass in the weight it samples by.
    uk_council_tax_references(
        household,
        definition=toy_area_draw_definition(),
        supports=toy_conditioned_supports(),
        band_d=invented_band_d(),
    )
    parents = _parents(household, copies)
    for column in ("region", "imd_decile", "council_tax_band"):
        assert (
            household.loc[copies, column].astype(str).to_numpy()
            == parents[column].astype(str).to_numpy()
        ).all(), column
    placed = household.loc[copies]
    assert (
        placed["local_authority"].to_numpy(dtype=object)
        == uk_local_authorities(placed["local_authority_code"]).to_numpy(dtype=object)
    ).all()
    rfdr_layer, _ = load_committed_rfdr_layer()
    assert np.array_equal(
        placed["in_rural_fuel_duty_relief_area"].to_numpy(dtype=bool),
        uk_rfdr_flags(placed, layer=rfdr_layer, supports=toy_conditioned_supports()),
    )
    # A Great Britain copy reads its BRMA off its own area through the layer,
    # as G4 reads a household's; G4 reads no LHA_category there.
    brma_layer, _ = load_committed_brma_layer()
    counts, _ = load_committed_brma_counts()
    great_britain = placed.loc[(placed["atomic_area_system"] != NI).to_numpy()]
    benunit = result.frame.table("benunit")
    expected = uk_area_brmas(
        result.frame.table("person"),
        benunit,
        great_britain,
        lha_category=np.full(len(benunit), _LHA_CATEGORIES[0], dtype=object),
        layer=brma_layer,
        count_resource=counts,
    )
    assert (great_britain["brma"].to_numpy(dtype=object) == expected).all()


@pytest.mark.parametrize("clones", [1, 3])
def test_every_root_and_every_other_column_keep_their_values(clones) -> None:
    household = _run(clones)[0].frame.table("household")
    split = _split(clones).frame.table("household")
    copies = _copies(household)
    pd.testing.assert_frame_equal(
        household.loc[~copies].reset_index(drop=True),
        split.loc[~copies].reset_index(drop=True),
    )
    kept = [c for c in household.columns if c not in _REWRITTEN | _MINTED]
    parents = _parents(household, copies)
    for column in kept:
        assert (
            household.loc[copies, column].astype(str).to_numpy()
            == parents[column].astype(str).to_numpy()
        ).all(), column


@pytest.mark.parametrize("clones", [1, 3])
def test_moved_copies_take_their_parents_council_tax_times_the_band_d_ratio(
    clones,
) -> None:
    result, _ = _run(clones)
    household = result.frame.table("household")
    person = result.frame.table("person")
    copies = _copies(household)
    parents = _parents(household, copies)
    values = invented_band_d().band_d
    new = household.loc[copies, "local_authority_code"].to_numpy(dtype=object)
    old = parents["local_authority_code"].to_numpy(dtype=object)
    great_britain = household.loc[copies, "region"].to_numpy() != "NORTHERN_IRELAND"
    moved = great_britain & (new != old)
    assert moved.any() and (~moved).any()
    for column in ("council_tax", "council_tax_rebate"):
        got = household.loc[copies, column].to_numpy(dtype=np.float64)
        was = parents[column].to_numpy(dtype=np.float64)
        expected = np.asarray(
            [
                float(Fraction(float(w)) * values[n] / values[o]) if m else w
                for w, n, o, m in zip(was, new, old, moved, strict=True)
            ],
            dtype=np.float64,
        )
        assert np.array_equal(_bits(got), _bits(expected)), column
    reduction = person.set_index("person_id")[_REDUCTION]
    by_household = person.groupby("person_household_id")[_REDUCTION].sum()
    copy_ids = household.loc[copies, "household_id"].to_numpy(dtype=np.int64)
    parent_ids = parents["household_id"].to_numpy(dtype=np.int64)
    for copy_id, parent_id, n, o, m in zip(
        copy_ids, parent_ids, new, old, moved, strict=True
    ):
        expected = float(by_household[parent_id])
        if m:
            expected = float(Fraction(expected) * values[n] / values[o])
        assert by_household[copy_id] == expected
    assert len(reduction) == len(person)
    # The reductions stay within the bill wherever they were.
    bill = household.set_index("household_id")["council_tax"]
    rebate = household.set_index("household_id")["council_tax_rebate"]
    gb = household.loc[
        household["region"] != "NORTHERN_IRELAND", "household_id"
    ].to_numpy()
    assert (rebate.loc[gb].to_numpy() <= bill.loc[gb].to_numpy()).all()
    assert (
        by_household.reindex(gb).fillna(0.0).to_numpy() <= bill.loc[gb].to_numpy()
    ).all()


def test_northern_irelands_copies_take_one_engine_call_over_their_households() -> None:
    result, engine = _run(3)
    household = result.frame.table("household")
    copies = _copies(household) & (household["atomic_area_system"] == NI).to_numpy()
    ((frame, variables, _),) = engine.calls
    assert variables == ("LHA_category",)
    assert set(frame.table("household")["household_id"]) == set(
        household.loc[copies, "household_id"]
    )


def test_clone_zero_copies_keep_their_keys_places_and_council_tax_as_k_grows() -> None:
    columns = [
        "household_id",
        IDENTITY_COLUMN,
        "atomic_area_code",
        "local_authority_code",
        "constituency_code",
        "brma",
        "council_tax",
        "council_tax_rebate",
    ]

    def clone_zero(clones: int) -> pd.DataFrame:
        household = _run(clones)[0].frame.table("household")
        rows = _copies(household) & (household[_CLONE] == 0).to_numpy()
        return household.loc[rows, columns].set_index("household_id")

    # A clone of a household tied on value with its other clones enters the
    # stratum at its share, so the selected clone-0 households can differ at
    # the stratum's edge; every copy both clone counts make is the same.
    one, three = clone_zero(1), clone_zero(3)
    shared = one.index.intersection(three.index)
    assert len(shared) >= len(one) // 2 > 0
    pd.testing.assert_frame_equal(one.loc[shared], three.loc[shared])


def test_the_evidence_counts_sources_rounded_and_prints_no_key_or_code() -> None:
    result, _ = _run(3)
    evidence = result.evidence()
    areas = evidence["copy_areas"]
    assert areas["counted_among"] == "clone_0"
    assert areas["validation"]["outcome"] == "pass"
    assert areas["levels"] == ["L0", "L1", "L2", "L3"]
    counts = areas["copy_source_households"]
    assert set(counts) == {
        "uk_ew_output_area_2021",
        "uk_scotland_output_area_2022",
        "uk_ni_data_zone_2021",
    }
    assert all(
        isinstance(v, int) or v in ("<3", "3-9", UK_WITHHELD) for v in counts.values()
    )
    council_tax = evidence["council_tax"]
    assert council_tax["counted_among"] == "clone_0"
    assert evidence["rewrites"] == list(hv.UK_HIGH_VALUE_SUPPORT_REWRITES)
    text = json.dumps(evidence, sort_keys=True)
    household = result.frame.table("household")
    for column in (IDENTITY_COLUMN, "atomic_area_code", "oa_code", "lsoa_code"):
        for value in household[column].dropna().astype(str).unique().tolist():
            assert value not in text, column


def test_a_path_with_a_later_copy_step_is_refused_by_name() -> None:
    frame = _spine(1)
    household = frame.table("household").copy()
    household["household_is_cgt_support_copy"] = False
    household["cgt_support_copy_index"] = np.zeros(len(household), dtype=np.int64)
    household.loc[household.index[0], "household_is_cgt_support_copy"] = True
    household.loc[household.index[0], "cgt_support_copy_index"] = 1
    with pytest.raises(ValueError, match="branch other than"):
        _support(_rebuilt(frame, household, frame.table("person")))


def test_the_packaged_stage_builds_the_transform_and_runs_it() -> None:
    stage = _stages()[hv.HIGH_VALUE_SUPPORT_STAGE_NAME]
    transform = hv.UKHighValueHomeSupportStageTransform(
        stage=stage,
        engine=_Engine(),
        supports=toy_conditioned_support_payloads(),
        band_d=invented_band_d(),
    )
    out = transform(_spine(1))
    household = out.table("household")
    assert household[HIGH_VALUE_SUPPORT_COPY_COLUMN].any()
    evidence = transform.checkpoint_metadata()["evidence"]
    assert evidence["stage"] == hv.HIGH_VALUE_SUPPORT_STAGE_NAME
    assert set(evidence) >= {"copy_areas", "council_tax", "rewrites"}


def test_the_council_tax_rescale_refuses_what_it_cannot_price_naming_columns() -> None:
    frame = _spine(1)
    household = frame.table("household")
    person = frame.table("person")
    rows = (household["region"] != "NORTHERN_IRELAND").to_numpy(dtype=bool)
    before = household["local_authority_code"].to_numpy(dtype=object)
    band_d = invented_band_d()
    unchanged = relocalise_uk_council_tax(
        household, person, rows=rows, authorities_before=before, band_d=band_d
    )
    assert not unchanged.moved.any()
    assert np.array_equal(_bits(unchanged.council_tax), _bits(household["council_tax"]))
    with pytest.raises(ValueError, match="align"):
        relocalise_uk_council_tax(
            household, person, rows=rows[1:], authorities_before=before, band_d=band_d
        )
    unpriced = before.copy()
    unpriced[np.flatnonzero(rows)[0]] = "E99999999"
    with pytest.raises(ValueError, match="has none"):
        relocalise_uk_council_tax(
            household, person, rows=rows, authorities_before=unpriced, band_d=band_d
        )
    missing = before.copy()
    missing[np.flatnonzero(rows)[0]] = None
    with pytest.raises(ValueError, match="held none"):
        relocalise_uk_council_tax(
            household, person, rows=rows, authorities_before=missing, band_d=band_d
        )
    with pytest.raises(TypeError, match="UKCouncilTaxBandD"):
        relocalise_uk_council_tax(
            household, person, rows=rows, authorities_before=before, band_d=object()
        )


@pytest.mark.parametrize("clones", [1, 3])
def test_the_packaged_mapping_gate_reads_the_stages_own_record_on_its_frame(
    clones,
) -> None:
    """The packaged high-value area mapping gate passes the stage's own
    receipt on the frame it wrote, which holds its copies, and fails that
    frame with a record that says not_run (microcosm#931)."""

    from importlib.resources import files

    from microcosm.build.uk_runtime.country_adapter import (
        UK_SYNTHETIC_SUPPORT_REGISTER,
        uk_spine_geography_binding,
    )
    from microcosm.build.uk_runtime.stage_health import uk_stage_health_gate

    result, _ = _run(clones)
    assert _copies(result.frame.table("household")).any()
    gates = json.loads(files("microcosm.build.uk").joinpath("checks.json").read_text())
    (entry,) = [
        gate
        for gate in gates["checks"]
        if gate["id"] == "uk_high_value_copy_area_mapping_integrity"
    ]
    assert entry["check"] == "uk_stage_atomic_mapping_integrity"
    parameters = entry["parameters"]
    payloads = toy_conditioned_support_payloads()

    def gate(evidence):
        return uk_stage_health_gate(
            evidence=evidence,
            stage=parameters["stage"],
            check="atomic_mapping_integrity",
            parameters=parameters,
            frame=result.frame,
            geography=uk_spine_geography_binding(
                payloads, register=UK_SYNTHETIC_SUPPORT_REGISTER
            ),
            supports=payloads,
        )

    evidence = result.evidence()
    passed = gate(evidence)
    assert passed.passed, passed.failures
    record = evidence[parameters["evidence_record"]]
    not_run = {**record["validation"], "outcome": "not_run"}
    failed = gate(
        {**evidence, parameters["evidence_record"]: {**record, "validation": not_run}}
    )
    assert not failed.passed
    assert (
        "high_value_home_support: atomic_mapping_integrity: the validation's outcome "
        "is not_run, but the phase's frame holds copies the stage places."
    ) in failed.failures


# --- the home a moved copy reads again (microcosm#1815) --------------------------------


def _codes(values) -> np.ndarray:
    return np.asarray(pd.Series(values).astype(str).to_numpy(), dtype=str)


def _moved_in_england_and_wales(household: pd.DataFrame) -> np.ndarray:
    """Among the copies, in their order: whether each is in England and
    Wales in a constituency other than its parent's."""

    copies = _copies(household)
    seat = _codes(household.loc[copies, "constituency_code"])
    was = _codes(_parents(household, copies)["constituency_code"])
    in_england_wales = np.char.startswith(seat, "E") | np.char.startswith(seat, "W")
    return in_england_wales & (seat != was)


@pytest.mark.parametrize("clones", [1, 3])
def test_a_moved_england_and_wales_copy_reads_its_home_at_its_new_constituency(
    clones,
) -> None:
    """A copy placed in another England and Wales constituency holds that
    constituency's knots at its parent's kept point, divided by the regional
    uprating's factor and multiplied back, as a household of that point holds
    there; its property total keeps its parent's other property. Every other
    copy keeps its parent's home and total bit for bit, and every copy its
    parent's kept draw and point."""

    spine = _localised_spine(clones)
    household = _localised_run(clones).frame.table("household")
    copies = _copies(household)
    parents = _parents(household, copies)
    moved = _moved_in_england_and_wales(household)
    seat = _codes(household.loc[copies, "constituency_code"])
    assert moved.any() and (~moved).any()
    assert (
        np.char.startswith(seat[~moved], "S") | np.char.startswith(seat[~moved], "N")
    ).any()

    value = household.loc[copies, "main_residence_value"].to_numpy(dtype=np.float64)
    total = household.loc[copies, "property_wealth"].to_numpy(dtype=np.float64)
    parent_value = parents["main_residence_value"].to_numpy(dtype=np.float64)
    parent_total = parents["property_wealth"].to_numpy(dtype=np.float64)
    assert (_bits(value[~moved]) == _bits(parent_value[~moved])).all()
    assert (_bits(total[~moved]) == _bits(parent_total[~moved])).all()
    for column in (RANK_BASIS_COLUMN, SLICE_POINT_COLUMN):
        assert (_bits(household.loc[copies, column]) == _bits(parents[column])).all(), (
            column
        )

    factors = regional_reference_factors(
        spine.table("household"), _REGIONAL, denominator_column=RANK_BASIS_COLUMN
    )
    knots = _seats(_toy_constituencies())
    point = parents[SLICE_POINT_COLUMN].to_numpy(dtype=np.float64)
    region = household.loc[copies, "region"].astype(str).to_numpy()
    for row in np.flatnonzero(moved):
        knot = float(np.interp(point[row], _GRID, knots[str(seat[row])]))
        factor = factors.get(str(region[row]))
        expected = knot if factor is None else knot / factor * factor
        assert _bits([value[row]]) == _bits([expected])
        assert abs(value[row] - knot) <= np.spacing(knot)
        assert value[row] != parent_value[row]
        assert np.isclose(
            total[row] - value[row],
            parent_total[row] - parent_value[row],
            rtol=1e-9,
            atol=1e-6,
        )


@pytest.mark.parametrize("clones", [1, 3])
def test_every_root_keeps_its_home_when_its_copies_read_theirs_again(clones) -> None:
    household = _localised_run(clones).frame.table("household")
    split = hv.split_high_value_support_households(
        _localised_spine(clones), stratum_lower=_STRATUM, copies=_COPIES
    ).frame.table("household")
    roots = ~_copies(household)
    pd.testing.assert_frame_equal(
        household.loc[roots].reset_index(drop=True),
        split.loc[roots].reset_index(drop=True),
    )


def test_clone_zero_copies_read_the_same_home_again_as_k_grows() -> None:
    """A clone-0 copy that both clone counts make reads the same home again,
    to the rounding of its clone's weights (microcosm#931)."""

    columns = ["household_id", "constituency_code", "main_residence_value"]

    def clone_zero(clones: int) -> pd.DataFrame:
        household = _localised_run(clones).frame.table("household")
        rows = _copies(household) & (household[_CLONE] == 0).to_numpy()
        return household.loc[rows, columns].set_index("household_id")

    one, three = clone_zero(1), clone_zero(3)
    shared = one.index.intersection(three.index)
    assert len(shared) >= len(one) // 2 > 0
    assert (
        one.loc[shared, "constituency_code"].astype(str)
        == three.loc[shared, "constituency_code"].astype(str)
    ).all()
    np.testing.assert_allclose(
        one.loc[shared, "main_residence_value"].to_numpy(dtype=np.float64),
        three.loc[shared, "main_residence_value"].to_numpy(dtype=np.float64),
        rtol=1e-12,
        atol=0.0,
    )


def test_the_evidence_counts_the_sources_whose_copies_read_their_home_again() -> None:
    result = _localised_run(3)
    evidence = result.evidence()
    resources = _home_values()
    household = result.frame.table("household")
    copies = _copies(household)
    moved = np.zeros(len(household), dtype=bool)
    moved[np.flatnonzero(copies)] = _moved_in_england_and_wales(household)
    clone_zero = (household[_CLONE] == 0).to_numpy()
    sources = household.loc[moved & clone_zero, "source_household_id"].nunique()
    assert evidence["home_value"] == {
        "cells": {"resource": CELLS_RESOURCE, "sha256": resources.cells_sha256},
        "knots": {"resource": KNOTS_RESOURCE, "sha256": resources.knots_sha256},
        "regional_reference": {
            "resource": UK_REGIONAL_LAND_VALUES_RESOURCE,
            "sha256": resources.regional_reference_sha256,
        },
        "slice_point_column": SLICE_POINT_COLUMN,
        "counted_among": "clone_0",
        "reread_copy_source_households": rounded_count(int(sources)),
    }
    assert evidence["rewrites"] == list(hv.UK_HIGH_VALUE_SUPPORT_REWRITES)
    assert {"main_residence_value", "property_wealth"} <= set(evidence["rewrites"])
    # A frame whose WAS stage localised no home reads none again.
    assert "home_value" not in _run(3)[0].evidence()
    assert "array" not in repr(result)


def test_the_kept_draw_without_the_kept_point_is_refused_by_name() -> None:
    frame = _localised_spine(1)
    household = frame.table("household").drop(columns=[SLICE_POINT_COLUMN])
    with pytest.raises(ValueError, match=SLICE_POINT_COLUMN) as caught:
        _support(_rebuilt(frame, household, frame.table("person")))
    assert RANK_BASIS_COLUMN in str(caught.value)


def test_the_transform_reads_homes_again_at_the_resources_it_is_given() -> None:
    stage = _stages()[hv.HIGH_VALUE_SUPPORT_STAGE_NAME]
    arguments = dict(
        stage=stage,
        engine=_Engine(),
        supports=toy_conditioned_support_payloads(),
        band_d=invented_band_d(),
    )
    with pytest.raises(TypeError, match="UKAreaHomeValuesResources"):
        hv.UKHighValueHomeSupportStageTransform(**arguments, home_values=object())
    transform = hv.UKHighValueHomeSupportStageTransform(
        **arguments, home_values=_home_values()
    )
    transform(_localised_spine(1))
    evidence = transform.checkpoint_metadata()["evidence"]
    assert evidence["home_value"]["knots"]["sha256"] == _home_values().knots_sha256


# --- the copy-area gate's holds on the copies placed again (microcosm#1815) -----------


@functools.cache
def _committed_run(clones: int):
    """The toy owners localised on the committed knots and regional
    reference, then the stage at the committed Band D, as a spine build runs
    it: the frame the packaged copy-area gate reads its two holds on."""

    from microcosm.build.uk_runtime.area_home_values import (
        load_committed_area_home_values_resources,
    )
    from microcosm.build.uk_runtime.council_tax_band_d import (
        load_uk_council_tax_band_d,
    )

    resources = load_committed_area_home_values_resources()
    frame = _spine(clones)
    household = frame.table("household").copy()
    weights = np.asarray(frame.weights_for("household").values, dtype=np.float64)
    drawn = household["main_residence_value"].to_numpy(dtype=np.float64)
    result = localise_area_home_values(household, weights, drawn, resources=resources)
    sources = household["source_household_id"].to_numpy(dtype=np.int64)
    household["main_residence_value"] = result.value
    household[RANK_BASIS_COLUMN] = result.rank_basis
    household[SLICE_POINT_COLUMN] = result.slice_point
    household["property_wealth"] = result.value + 20_000.0 + 1_250.0 * sources
    household = uprate_household_property_by_region(
        household, resources.regional_reference, denominator_column=RANK_BASIS_COLUMN
    )
    brma_layer, brma_sha = load_committed_brma_layer()
    counts, counts_sha = load_committed_brma_counts()
    rfdr_layer, rfdr_sha = load_committed_rfdr_layer()
    return hv.support_uk_high_value_homes(
        _rebuilt(frame, household, frame.table("person")),
        definition=toy_area_draw_definition(),
        supports=toy_conditioned_supports(),
        engine=_Engine(),
        brma_layer=brma_layer,
        brma_layer_sha256=brma_sha,
        count_resource=counts,
        count_resource_sha256=counts_sha,
        rfdr_layer=rfdr_layer,
        rfdr_layer_sha256=rfdr_sha,
        band_d=load_uk_council_tax_band_d(),
        home_values=resources,
        stratum_lower=_STRATUM,
        copies=_COPIES,
    )


def _copy_area_gate(frame: Frame):
    """The packaged copy-area gate on ``frame``."""

    from importlib.resources import files

    from microcosm.build.uk_runtime.stage_health import uk_stage_health_gate

    gates = json.loads(files("microcosm.build.uk").joinpath("checks.json").read_text())
    (entry,) = [
        gate for gate in gates["checks"] if gate["id"] == "uk_copy_area_agreement"
    ]
    assert entry["check"] == "uk_stage_copy_area_agreement"
    parameters = entry["parameters"]
    assert parameters["rescaled_by_copy_layer"] == {
        "high_value_support": ["council_tax", "council_tax_rebate"]
    }
    assert parameters["home_values"] == {
        "cells": CELLS_RESOURCE,
        "knots": KNOTS_RESOURCE,
    }
    return uk_stage_health_gate(
        evidence={"stage": parameters["stage"]},
        stage=parameters["stage"],
        check="copy_area_agreement",
        parameters=parameters,
        frame=frame,
    )


def _with_household(frame: Frame, household: pd.DataFrame) -> Frame:
    return _rebuilt(frame, household, frame.table("person"))


@pytest.mark.parametrize("clones", [1, 3])
def test_the_packaged_copy_area_gate_passes_the_stages_own_frame(clones) -> None:
    """The stage's frame, with copies placed in other authorities and other
    constituencies, passes both holds: each copy's bill is its parent's
    carried to its authority, and each home is its key's knots at its kept
    point, its committed (MSOA, band) cell's where it reads one, else its
    constituency's (microcosm#1521)."""

    result = _committed_run(clones)
    household = result.frame.table("household")
    copies = _copies(household)
    parents = _parents(household, copies)
    assert (
        household.loc[copies, "local_authority_code"].to_numpy(dtype=object)
        != parents["local_authority_code"].to_numpy(dtype=object)
    ).any()
    assert _moved_in_england_and_wales(household).any()
    # Some toy owners read a committed cell and some fall back.
    _, source = _committed_keys(household)
    owners = household["main_residence_value"].to_numpy(dtype=np.float64) > 0
    seats = _codes(household["constituency_code"])
    in_england_wales = np.char.startswith(seats, "E") | np.char.startswith(seats, "W")
    assert (source[owners & in_england_wales] == 1).any()
    assert (source[owners & in_england_wales] != 1).any()
    passed = _copy_area_gate(result.frame)
    assert passed.passed, passed.failures
    assert passed.details["rescaled"] == {"high_value_support": True}
    assert passed.details["home_values_on_knots"] is True


def test_the_copy_area_gate_fails_a_moved_copy_that_kept_its_parents_bill() -> None:
    result = _committed_run(3)
    household = result.frame.table("household")
    copies = np.flatnonzero(_copies(household))
    parents = _parents(household, _copies(household))
    moved = (
        household["local_authority_code"].to_numpy(dtype=object)[copies]
        != parents["local_authority_code"].to_numpy(dtype=object)
    ) & (household["region"].to_numpy(dtype=object)[copies] != NI)
    differs = moved & (
        household["council_tax"].to_numpy()[copies] != parents["council_tax"].to_numpy()
    )
    assert differs.any()
    row = int(copies[np.flatnonzero(differs)[0]])
    kept = household.copy()
    kept.iloc[row, kept.columns.get_loc("council_tax")] = float(
        parents["council_tax"].to_numpy()[np.flatnonzero(differs)[0]]
    )
    failed = _copy_area_gate(_with_household(result.frame, kept))
    assert not failed.passed
    assert failed.failures == (
        "cgt_residential_split: copy_area_agreement: high_value_support: a copy's "
        "council_tax is not its parent's carried to the copy's local_authority_code.",
    )
    assert failed.details["rescaled"] == {"high_value_support": False}


def _committed_keys(household: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Each row's text key on the committed value block, as the area home
    values key it, and its source code: its cell's row where it reads one,
    else its constituency."""

    from microcosm.build.uk_runtime.area_home_values import (
        load_committed_area_home_values_resources,
    )

    row, source = home_value_keys(
        msoa_code=household["msoa_code"].to_numpy(dtype=object),
        council_tax_band=household["council_tax_band"].to_numpy(dtype=object),
        band_available=home_value_band_available(household),
        cells=load_committed_area_home_values_resources().cells,
    )
    seat = _codes(household["constituency_code"])
    key = np.where(source == 1, np.char.add("cell:", row.astype(str)), seat)
    return key, source


def test_the_copy_area_gate_fails_a_moved_copy_that_kept_its_parents_home() -> None:
    result = _committed_run(3)
    household = result.frame.table("household")
    copies = np.flatnonzero(_copies(household))
    parents = _parents(household, _copies(household))
    # The copies whose key moved: their cell, or their constituency where
    # they fall back (microcosm#1521).
    key, _ = _committed_keys(household)
    parent_key, _ = _committed_keys(parents)
    seats = _codes(household.loc[_copies(household), "constituency_code"])
    in_england_wales = np.char.startswith(seats, "E") | np.char.startswith(seats, "W")
    moved = np.flatnonzero(in_england_wales & (key[copies] != parent_key))
    assert len(moved)
    row = int(copies[moved[0]])
    kept = household.copy()
    kept.iloc[row, kept.columns.get_loc("main_residence_value")] = float(
        parents["main_residence_value"].to_numpy()[moved[0]]
    )
    failed = _copy_area_gate(_with_household(result.frame, kept))
    assert not failed.passed
    assert failed.failures == (
        "cgt_residential_split: copy_area_agreement: an England and Wales owner's "
        "main_residence_value is not its key's knots at its "
        "main_residence_value_slice_point: its (msoa_code, council_tax_band) "
        "cell's, else its constituency_code's.",
    )
    assert failed.details["home_values_on_knots"] is False
    # A frame that carries no kept point cannot be held, and says so by name.
    without = household.drop(columns=[SLICE_POINT_COLUMN])
    absent = _copy_area_gate(_with_household(result.frame, without))
    assert not absent.passed
    assert SLICE_POINT_COLUMN in absent.failures[0]
