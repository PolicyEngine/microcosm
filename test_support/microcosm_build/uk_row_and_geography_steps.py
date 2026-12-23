"""Inputs for the UK steps that add rows or place households.

The per-function test of those steps
(``test_uk_row_and_geography_step_table_copies``) runs each on one of these:

- :func:`gains_population`: households with capital gains, wealth, tenure and
  home values, for the capital gains and high-value home steps;
- :func:`spi_support_population` and :func:`band_donor_propensity`: the SPI
  support channel's output and an invented propensity table, for the SPI
  income band donors;
- the toy spine (``uk_conditioned_support_fixtures``) at each geography step's
  place: :func:`spine_at`;
- :func:`private_renters` and :func:`high_value_owners`: the placed spine with
  the housing columns those steps read;
- :func:`ladder_households`, :func:`toy_ladder`, :func:`rowwise_crosswalk`
  and :func:`rowwise_people`: tables for the ladder and row-wise geography
  functions;
- :func:`build_sized_gains_frame`: tables with a full build's columns, for the
  memory trace of the capital gains clone.

Every value is invented. The resources the steps read (BRMA and fuel-relief
layers, private-rent quantiles, the Advani-Summers distribution and HMRC's
asset-type facts) are the committed ones.
"""

from __future__ import annotations

import dataclasses
import functools
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime import assemble_uk_oa_ladder, load_uk_oa_ladder
from microcosm.build.uk_runtime.cgt_asset_type import (
    CGT_STOCK_HOUSEHOLD_COLUMNS,
    CGT_STOCK_PERSON_COLUMNS,
    HMRCCGTAssetTypeFacts,
    load_hmrc_cgt_asset_type_facts,
)
from microcosm.build.uk_runtime.cgt_imputation import (
    UK_CGT_TAXABLE_INCOME_PROXY_COMPONENTS,
)
from microcosm.build.uk_runtime.national_frame import (
    uk_household_weight_kind,
    uk_national_frame,
    uk_time_period,
)
from microcosm.build.uk_runtime.spi_band_donors import (
    SPI_INCOME_BAND_DONOR_LOWER_BOUNDS,
    SPI_INCOME_BAND_TARGET_COLUMNS,
    age_band_lower_bound,
)
from microcosm.build.uk_runtime.spi_support import build_uk_spi_support_channel
from microcosm.build.uk_runtime.spine_geography import (
    assign_uk_spi_copy_areas,
    assign_uk_spine_areas,
    assign_uk_spine_brmas,
    flag_uk_spine_rfdr,
    load_committed_brma_counts,
    load_committed_brma_layer,
    load_committed_rfdr_layer,
    resolve_uk_spine_local_authorities,
)
from microcosm.frame import Frame
from test_support.microcosm_build.uk_area_home_values import (
    toy_area_home_values_resources,
)
from test_support.microcosm_build.uk_cgt_support import (
    BAND_INCOMES,
    PARAMETERS,
    support_tables,
)
from test_support.microcosm_build.uk_conditioned_support_fixtures import (
    TOY_HOUSEHOLDS,
    invented_copy_picks,
    toy_conditioned_supports,
    toy_spine_frame,
    with_invented_support_channel,
)
from test_support.microcosm_build.uk_council_tax_fixtures import (
    toy_area_draw_definition,
)
from test_support.microcosm_build.uk_ladder_rowwise_clone import (
    _ladder_frame,
    _ladder_metadata,
)
from test_support.microcosm_build.uk_sub_pool_engine import SubPoolByOwnMaterialize

#: The geographic clones of the toy spine the geography steps run on.
SPINE_CLONES = 2
#: The households of :func:`gains_population`.
GAINS_HOUSEHOLDS = 36
#: The people in each household of :func:`gains_population`, by age, in turn.
_GAINS_HOUSEHOLD_AGES = ((45,), (47, 44), (52, 49, 15), (38, 36, 9, 6))
#: The local housing allowance categories the stand-in engine hands out.
_LHA_CATEGORIES = ("A", "B", "C", "D", "E")


class InventedLHAEngine(SubPoolByOwnMaterialize):
    """A stand-in for the UK rules engine that answers ``LHA_category``.

    Each benefit unit's category is invented from its own id, modulo five.
    """

    country = "uk"

    def materialize(self, frame, variables, period):
        benunit_ids = frame.table("benunit")["benunit_id"].to_numpy(dtype=np.int64)
        return {
            "LHA_category": np.asarray(
                [_LHA_CATEGORIES[int(benunit_id) % 5] for benunit_id in benunit_ids],
                dtype=object,
            )
        }


# --- Capital gains and high-value homes ----------------------------------------------


@functools.cache
def gains_population() -> Frame:
    """Households of one to four people, with capital gains and wealth.

    About half the adults report gains; every fifth household holds other
    residential property; every fourth rents privately and the rest own
    outright. Each household is its own source household.
    """

    rng = np.random.default_rng(336)
    incomes = list(BAND_INCOMES.values())
    ages = [
        _GAINS_HOUSEHOLD_AGES[position % len(_GAINS_HOUSEHOLD_AGES)]
        for position in range(GAINS_HOUSEHOLDS)
    ]
    person, benunit, household, weights = support_tables(
        weights=rng.integers(400, 2_000, GAINS_HOUSEHOLDS).astype(float),
        wealth=np.round(rng.lognormal(11.0, 1.5, GAINS_HOUSEHOLDS), 2),
        incomes=[
            incomes[position % len(incomes)] for position in range(GAINS_HOUSEHOLDS)
        ],
        ages=ages,
        benunits=[
            tuple(0 if member < 2 else 1 for member in range(len(members)))
            for members in ages
        ],
        channels=["frs"] * GAINS_HOUSEHOLDS,
    )
    adults = person["age"].to_numpy() >= 18
    person["capital_gains"] = np.where(
        adults & (rng.random(len(person)) < 0.5),
        np.round(rng.lognormal(9.0, 1.5, len(person)), 2),
        0.0,
    )
    for column in CGT_STOCK_PERSON_COLUMNS:
        if column not in person.columns:
            person[column] = 0.0
    person["dividend_income"] = np.where(
        adults, np.round(rng.random(len(person)) * 4_000.0, 2), 0.0
    )
    for column in CGT_STOCK_HOUSEHOLD_COLUMNS:
        if column not in household.columns:
            household[column] = 0.0
    positions = np.arange(GAINS_HOUSEHOLDS)
    household["other_residential_property_value"] = np.where(
        positions % 5 == 0, 150_000.0, 0.0
    )
    household["tenure_type"] = np.where(
        positions % 4 == 3, "RENT_PRIVATELY", "OWNED_OUTRIGHT"
    ).astype(object)
    household["source_household_id"] = household["household_id"]
    household["main_residence_value"] = np.round(
        rng.lognormal(12.6, 0.8, GAINS_HOUSEHOLDS), 0
    )
    return uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        household_weights=weights,
        time_period="2024",
    )


def without_capital_gains(frame: Frame) -> Frame:
    """``frame`` with every person's capital gains at zero, as the steps that
    impute them first find it."""

    return frame.replace_tables(person=frame.table("person").assign(capital_gains=0.0))


def residential_split_facts(frame: Frame) -> HMRCCGTAssetTypeFacts:
    """HMRC's asset-type facts with the liable totals at three tenths of what
    ``frame``'s people above the annual exempt amount hold, so the split
    finds households to move."""

    person = frame.table("person")
    household = frame.table("household")
    weight_by_household = pd.Series(
        frame.weights_for("household").values, index=household["household_id"]
    )
    person_weights = (
        person["person_household_id"].map(weight_by_household).to_numpy(dtype=float)
    )
    gains = person["capital_gains"].to_numpy(dtype=float)
    liable = gains > PARAMETERS.annual_exempt_amount
    taxpayers = 0.3 * float(person_weights[liable].sum())
    liable_gains = 0.3 * float((person_weights[liable] * gains[liable]).sum())
    return dataclasses.replace(
        load_hmrc_cgt_asset_type_facts(),
        table8a_taxpayers_total=taxpayers,
        table8a_gains_total=liable_gains,
        table8b_individuals_taxpayers=taxpayers,
        table8b_individuals_gains=liable_gains,
        table8b_all_taxpayers=taxpayers,
        table8b_all_gains=liable_gains,
    )


# --- SPI income band donors ----------------------------------------------------------

#: The households of :func:`spi_support_population`.
_SPI_HOUSEHOLDS = 80


@functools.cache
def spi_support_population() -> Frame:
    """Eighty households of an adult claimant and a child, through the SPI
    support channel, which copies about a dozen of them."""

    household_ids = np.arange(1, _SPI_HOUSEHOLDS + 1, dtype=np.int64)
    person = pd.DataFrame(
        {
            "person_id": np.r_[household_ids * 10 + 1, household_ids * 10 + 2],
            "person_benunit_id": np.r_[household_ids, household_ids],
            "person_household_id": np.r_[household_ids, household_ids],
            "age": np.r_[30 + (household_ids * 7) % 31, np.full(_SPI_HOUSEHOLDS, 9)],
            "is_uc_claimant": np.r_[
                np.ones(_SPI_HOUSEHOLDS, dtype=bool),
                np.zeros(_SPI_HOUSEHOLDS, dtype=bool),
            ],
            "gender": np.r_[
                np.where(household_ids % 2 == 0, "MALE", "FEMALE"),
                np.where(household_ids % 3 == 0, "MALE", "FEMALE"),
            ],
            "employment_income": np.r_[
                np.linspace(12_000.0, 95_000.0, _SPI_HOUSEHOLDS),
                np.zeros(_SPI_HOUSEHOLDS),
            ],
        }
    )
    benunit = pd.DataFrame({"benunit_id": household_ids})
    household = pd.DataFrame(
        {
            "household_id": household_ids,
            "household_weight": 90.0 + (household_ids % 11) * 9.5,
            "region": np.where(household_ids % 3 == 0, "SOUTH_EAST", "LONDON"),
        }
    )
    support = build_uk_spi_support_channel(
        person,
        benunit,
        household,
        expected_spi_households=12,
        seed=42,
        source_year=2024,
        zero_weight_declarations=(),
    )
    return uk_national_frame(
        person=support.person,
        benunit=support.benunit,
        household=support.household,
        time_period="2024",
        weight_kind=support.household_weight_kind,
        household_weights=support.household["household_weight"].to_numpy(dtype=float),
        mass_log=support.mass_log,
    )


def band_donor_propensity(frame: Frame) -> pd.DataFrame:
    """An invented propensity table: in every band, London holds 0.6 of the
    target and the South East 0.4, split equally over both sexes and the age
    bands of ``frame``'s adults."""

    ages = frame.table("person")["age"].to_numpy(dtype=float)
    age_bands = sorted({int(band) for band in age_band_lower_bound(ages[ages >= 16])})
    sex_age_share = 1.0 / (2 * len(age_bands))
    rows = [
        (region, gender, age_band, int(band), region_share, sex_age_share)
        for band in SPI_INCOME_BAND_DONOR_LOWER_BOUNDS
        for region, region_share in (("LONDON", 0.6), ("SOUTH_EAST", 0.4))
        for gender in ("MALE", "FEMALE")
        for age_band in age_bands
    ]
    table = pd.DataFrame(rows, columns=list(SPI_INCOME_BAND_TARGET_COLUMNS[:-1]))
    table["target_share"] = table["region_share"] * table["sex_age_share"]
    return table.loc[:, list(SPI_INCOME_BAND_TARGET_COLUMNS)]


# --- The toy spine's geography -------------------------------------------------------


@functools.cache
def geography_resources() -> dict[str, object]:
    """The committed layers the geography steps read, and their digests."""

    brma_layer, brma_layer_sha256 = load_committed_brma_layer()
    count_resource, count_resource_sha256 = load_committed_brma_counts()
    rfdr_layer, rfdr_layer_sha256 = load_committed_rfdr_layer()
    return {
        "brma_layer": brma_layer,
        "brma_layer_sha256": brma_layer_sha256,
        "count_resource": count_resource,
        "count_resource_sha256": count_resource_sha256,
        "rfdr_layer": rfdr_layer,
        "rfdr_layer_sha256": rfdr_layer_sha256,
    }


def copy_area_arguments() -> dict[str, object]:
    """The keyword arguments of the steps that place copies, with a fresh
    stand-in engine."""

    return {
        "definition": toy_area_draw_definition(),
        "supports": toy_conditioned_supports(),
        "engine": InventedLHAEngine(),
        **geography_resources(),
    }


#: The geography steps in the spine's order; :func:`spine_at` runs those
#: before the one it is given.
SPINE_STEPS = (
    "assign_uk_spine_areas",
    "resolve_uk_spine_local_authorities",
    "flag_uk_spine_rfdr",
    "assign_uk_spine_brmas",
    "with_invented_support_channel",
    "assign_uk_spi_copy_areas",
    "placed",
)


def run_spine_step(name: str, frame: Frame) -> Frame:
    """The result frame of the geography step ``name`` on ``frame``."""

    resources = geography_resources()
    if name == "assign_uk_spine_areas":
        return assign_uk_spine_areas(
            frame,
            definition=toy_area_draw_definition(),
            supports=toy_conditioned_supports(),
        ).frame
    if name == "resolve_uk_spine_local_authorities":
        return resolve_uk_spine_local_authorities(frame).frame
    if name == "flag_uk_spine_rfdr":
        return flag_uk_spine_rfdr(
            frame,
            layer=resources["rfdr_layer"],
            layer_sha256=resources["rfdr_layer_sha256"],
            supports=toy_conditioned_supports(),
        ).frame
    if name == "assign_uk_spine_brmas":
        return assign_uk_spine_brmas(
            frame,
            lha_category=InventedLHAEngine().materialize(
                frame, ("LHA_category",), uk_time_period(frame)
            )["LHA_category"],
            layer=resources["brma_layer"],
            layer_sha256=resources["brma_layer_sha256"],
            count_resource=resources["count_resource"],
            count_resource_sha256=resources["count_resource_sha256"],
        ).frame
    if name == "with_invented_support_channel":
        return with_invented_support_channel(frame, invented_copy_picks)
    if name == "assign_uk_spi_copy_areas":
        return assign_uk_spi_copy_areas(frame, **copy_area_arguments()).frame
    raise ValueError(f"No geography step is named {name!r}.")


@functools.cache
def spine_at(name: str) -> Frame:
    """The toy spine at ``SPINE_CLONES`` clones, as it reaches step ``name``:
    "placed" is the spine after every step, its SPI copies placed."""

    position = SPINE_STEPS.index(name)
    if position == 0:
        return toy_spine_frame(clones=SPINE_CLONES)
    previous = SPINE_STEPS[position - 1]
    return run_spine_step(previous, spine_at(previous))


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


@functools.cache
def private_renters() -> Frame:
    """The placed spine with a tenure, bedrooms and a rent for every household.

    By its source household: half rent privately, at a rent rising with the
    source, and the rest own, with or without a mortgage, at no rent.
    """

    frame = spine_at("placed")
    household = frame.table("household").copy()
    sources = household["source_household_id"].to_numpy(dtype=np.int64)
    rents_privately = sources % 2 == 1
    household["tenure_type"] = pd.Series(
        np.where(
            rents_privately,
            "RENT_PRIVATELY",
            np.where(sources % 4 == 0, "OWNED_OUTRIGHT", "OWNED_WITH_MORTGAGE"),
        ),
        index=household.index,
        dtype=object,
    )
    household["num_bedrooms"] = (1 + sources % 3).astype(np.int64)
    household["rent"] = np.where(rents_privately, 7_200.0 + 300.0 * sources, 0.0)
    return _rebuilt(frame, household, frame.table("person"))


@functools.cache
def high_value_owners() -> Frame:
    """The placed spine with every household an owner, its home's value and
    its council tax, each by its source household; the rebate equals the
    reduction its first person carries."""

    frame = spine_at("placed")
    household = frame.table("household").copy()
    person = frame.table("person").copy()
    sources = household["source_household_id"].to_numpy(dtype=np.int64)
    household["tenure_type"] = pd.array(
        ["OWNED_OUTRIGHT"] * len(household), dtype="string"
    )
    household["main_residence_value"] = 150_000.0 + 12_500.0 * sources
    bill = np.round(1_000.0 + 37.25 * sources, 2)
    reduction = np.where(sources % 3 == 0, np.round(0.25 * bill, 2), 0.0)
    household["council_tax"] = bill
    household["council_tax_rebate"] = reduction
    first = ~person["person_household_id"].duplicated().to_numpy(dtype=bool)
    reduction_by_household = pd.Series(
        reduction, index=household["household_id"].to_numpy()
    )
    carried = person["person_household_id"].map(reduction_by_household).to_numpy(float)
    person["council_tax_benefit_reported"] = np.where(first, carried, 0.0)
    return _rebuilt(frame, household, person)


@functools.cache
def toy_home_values():
    """Invented home values for every England and Wales constituency of the
    toy supports, rising with the code's place in sorted order."""

    codes: set[str] = set()
    for support in toy_conditioned_supports().values():
        codes |= {str(code) for code in support.arrays["constituency_code"].tolist()}
    constituencies = sorted(code for code in codes if code[:1] in ("E", "W"))
    regions = sorted({str(household.region) for household in TOY_HOUSEHOLDS})
    return toy_area_home_values_resources(
        {
            code: [90_000.0 + 7_000.0 * rank, 210_000.0, 640_000.0 + 1_000.0 * rank]
            for rank, code in enumerate(constituencies)
        },
        {
            "values": [
                {"region": region, "avg_house_price": 250_000.0} for region in regions
            ]
        },
        grid=(0.0, 0.5, 1.0),
        cap=2_000_000.0,
    )


# --- The ladder and row-wise geography -----------------------------------------------


def ladder_households() -> pd.DataFrame:
    """Eight households, two in each of London, Wales, Scotland and Northern
    Ireland."""

    return pd.DataFrame(
        {
            "household_id": np.arange(1, 9, dtype=np.int64),
            "household_weight": np.linspace(10.0, 45.0, 8),
            "region": ["LONDON", "WALES", "SCOTLAND", "NORTHERN_IRELAND"] * 2,
        }
    )


@functools.cache
def toy_ladder():
    """The synthetic output-area ladder of ``uk_ladder_rowwise_clone``."""

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "toy_ladder.npz"
        np.savez_compressed(
            path, **assemble_uk_oa_ladder(_ladder_frame(), _ladder_metadata())
        )
        return load_uk_oa_ladder(path)


def rowwise_crosswalk() -> pd.DataFrame:
    """An invented output-area crosswalk: two areas in London, one in each
    other country."""

    areas = (
        ("E0001", "E06000063", "E14000001", "E12000007", "England", 100),
        ("E0002", "E06000064", "E14000002", "E12000007", "England", 200),
        ("W0001", "W06000001", "W07000041", "W99999999", "Wales", 80),
        ("S0001", "S12000033", "S14000001", "S99999999", "Scotland", 90),
        ("N0001", "N09000001", "N05000001", "N99999999", "Northern Ireland", 70),
    )
    return pd.DataFrame(
        [
            {
                "oa_code": area,
                "lsoa_code": f"{area[0]}01{area[-2:]}",
                "msoa_code": f"{area[0]}02{area[-2:]}",
                "la_code": authority,
                "constituency_code": constituency,
                "region_code": region,
                "country": country,
                "population": population,
            }
            for area, authority, constituency, region, country, population in areas
        ]
    )


def rowwise_people() -> pd.DataFrame:
    """Twelve people, two in each of six households."""

    return pd.DataFrame(
        {
            "person_id": np.arange(101, 113, dtype=np.int64),
            "person_household_id": np.repeat(np.arange(1, 7, dtype=np.int64), 2),
            "age": np.arange(12, 24, dtype=np.int64),
            "employment_income": np.linspace(0.0, 55_000.0, 12),
        }
    )


# --- A build-sized frame for the capital gains clone ---------------------------------

#: The columns of each table of a build at the capital gains clone, by kind,
#: as the one-copy build's survey and take-up stages leave them (the same
#: counts as the childcare take-up step's memory test).
BUILD_COLUMNS = {
    "person": {"number": 141, "flag": 43, "text": 25},
    "benunit": {"number": 12, "flag": 14, "text": 2},
    "household": {"number": 106, "flag": 14, "text": 24},
}
#: People per household and benefit units per household in the one-copy build
#: (2.15 and 1.16: ``entity_row_counts`` in ``uk/spine_candidate_acceptance.json``),
#: as twenty households of these shapes: the people of each benefit unit.
_HOUSEHOLD_SHAPES = ((1,),) * 8 + ((2,),) * 6 + ((3,),) * 2 + ((2, 2),) * 3 + ((5,),)


def column_kind(dtype) -> str:
    """ "flag", "number" or "text": the kind of column ``dtype`` holds."""

    if pd.api.types.is_bool_dtype(dtype):
        return "flag"
    return "number" if pd.api.types.is_numeric_dtype(dtype) else "text"


def build_sized_gains_frame(*, people: int) -> Frame:
    """About ``people`` people in households of the build's shapes, with the
    build's columns, as the capital gains clone receives them.

    Each benefit unit's first person is an adult of 40 and the rest are
    children; every adult has an invented income in each component the clone's
    prior reads.
    """

    people_of_shapes = sum(sum(shape) for shape in _HOUSEHOLD_SHAPES)
    households = people // people_of_shapes * len(_HOUSEHOLD_SHAPES)
    household_ids = np.arange(1, households + 1, dtype=np.int64)
    shapes = [
        _HOUSEHOLD_SHAPES[position % len(_HOUSEHOLD_SHAPES)]
        for position in range(households)
    ]
    unit_households = np.repeat(household_ids, [len(shape) for shape in shapes])
    unit_sizes = np.array([size for shape in shapes for size in shape])
    unit_ids = np.arange(1, len(unit_sizes) + 1, dtype=np.int64)
    person_units = np.repeat(unit_ids, unit_sizes)
    position_in_unit = np.arange(len(person_units)) - np.repeat(
        np.cumsum(unit_sizes) - unit_sizes, unit_sizes
    )
    values = np.random.default_rng(20261222)
    adults = position_in_unit == 0
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, len(person_units) + 1, dtype=np.int64),
            "person_benunit_id": person_units,
            "person_household_id": unit_households[person_units - 1],
            "age": np.where(adults, 40, 8).astype(np.int64),
            **{
                component: np.where(
                    adults,
                    np.round(values.random(len(person_units)) * 20_000.0, 2),
                    0.0,
                )
                for component in UK_CGT_TAXABLE_INCOME_PROXY_COMPONENTS
            },
        }
    )
    benunit = pd.DataFrame({"benunit_id": unit_ids})
    household = pd.DataFrame({"household_id": household_ids, "region": "LONDON"})
    tables = {"person": person, "benunit": benunit, "household": household}
    for entity, counts in BUILD_COLUMNS.items():
        rows = len(tables[entity])
        makers = {
            "number": lambda rows=rows: values.random(rows),
            "flag": lambda rows=rows: values.random(rows) < 0.5,
            "text": lambda rows=rows: pd.array(["value"] * rows, dtype="str"),
        }
        held = Counter(map(column_kind, tables[entity].dtypes))
        others = {
            f"{entity}_{kind}_{number}": makers[kind]()
            for kind, count in counts.items()
            for number in range(count - held[kind])
        }
        tables[entity] = pd.concat(
            [tables[entity], pd.DataFrame(others, copy=False)], axis="columns"
        )
    return uk_national_frame(
        **tables, household_weights=np.ones(households), time_period="2024"
    )
