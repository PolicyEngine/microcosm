"""The spine's BRMA, private-rent, council-tax and high-value support stages on
all three systems, through the installed engine.

microcosm#931 (C-37). H2's households cycle through four Great Britain
regions, so the parity fixture cannot show the BRMA stages on Northern
Ireland's households. This stand-in carries households of England and Wales,
Scotland and Northern Ireland: test support's invented ``TOY_HOUSEHOLDS``,
cloned and keyed by the spine's own expansion and identity steps
(``toy_spine_frame``) and placed on the toy conditioned supports by
atomic_area_assign, local_authority and rfdr, each stage run as the packaged
spec declares it. area_brma then runs on the installed policyengine-uk
engine, and spi_copy_areas on invented SPI copies
(``with_invented_support_channel``), whose Northern Ireland copies take the
stage's one engine call over their households alone: the copy stage's first
run on the real engine. private_rent then reads the rents of the frame the
two left, with the housing spi_housing_shell would give it invented: H2's
root households all own their homes, so this stand-in is where the spine's
rent re-draw meets the BRMAs its own stages drew. council_tax_localise then
prices the council tax of the frame private_rent left, invented as frs_council_tax
and the housing shell would leave it (``with_toy_council_tax``), at the
committed 2024-25 Band D: H2 has no Northern Ireland household, so this
stand-in is where the localisation meets Northern Ireland's households and
their SPI copies (microcosm#931). high_value_home_support then splits the top
value stratum of the frame council_tax_localise left, every household
invented as an owner (``_owned``), and places its copies: its Northern
Ireland copies take the stage's one engine call over their households, later
in the spine than the copy stage's and on a frame that also carries home
values and localised council tax. H2 has no Northern Ireland household, so
this stand-in is where that call meets the installed engine (microcosm#931).

At one geographic clone and at two:

- every ``local_authority`` the stages write, the households' and their
  copies', is a member of the installed engine's LocalAuthority enum;
- area_brma's Northern Ireland BRMAs are those frs_brma's draw gives the same
  households on the same engine's LHA_category, and Great Britain's are the
  area-to-BRMA layer's for the drawn areas; its one engine call runs one
  simulation per clone;
- spi_copy_areas makes one engine call, of one simulation, over the Northern
  Ireland copies' households alone, and gives those copies the BRMAs
  frs_brma's draw gives them on that call's frame, keyed on their own benefit
  units; Great Britain's copies read the layer for their new areas;
- that call, a declared sub-pool read the adapter's population guard judges
  as it judges a batch (microcosm#1815), gives the copies the LHA_category,
  and so the BRMAs, a call over the whole frame the stage cut it from gives
  them, which at two clones runs clone by clone under the guard;
- private_rent re-draws every Great Britain private renter's rent, the
  households' and their copies', off the list of the BRMA those stages gave
  it, so every such BRMA has a list for the renter's bedrooms, and leaves
  Northern Ireland's rents and every other column as they were;
- council_tax_localise leaves Northern Ireland's council tax, rebate and
  reduction bit for bit, an SPI copy of a Northern Ireland household among
  the rows; gives every Great Britain row on a ratio path its bill times the
  ratio of its draw cell, the SPI copies at L2 or L3 by their band, and moves
  some; holds every
  Great Britain reduction and rebate within the new bill; keeps the paid bill
  from before it as ``council_tax_frs_bill``; and changes no other column;
- high_value_home_support copies households of Northern Ireland and of Great
  Britain, makes one engine call, of one simulation, over its Northern
  Ireland copies' households alone, and gives those copies the BRMAs
  frs_brma's draw gives them on that call's frame; that call gives them the
  LHA_category, and so the BRMAs, a call over the whole frame the stage cut
  it from gives them, which at two clones runs clone by clone under the
  guard; Great Britain's copies read the layer for their new areas, and
  every other row keeps its BRMA.

Invented data only; assertion messages give stages, columns and K, never a
value, a key or an id.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.uk_runtime.brma_area_layer import NI_SYSTEM, area_brmas
from microcosm.build.uk_runtime.frs_brma import (
    UK_BRMA_DECLARED_SEEDS,
    UK_BRMA_PREDICTORS,
    draw_household_brmas,
    load_brma_count_resource,
)
from microcosm.build.uk_runtime.high_value_home_support import (
    HIGH_VALUE_SUPPORT_STAGE_NAME,
    UKHighValueHomeSupportStageTransform,
    split_high_value_support_households,
)
from microcosm.build.uk_runtime.household_lineage import HIGH_VALUE_SUPPORT_COPY_COLUMN
from microcosm.build.uk_runtime.local_authority_input import (
    local_authority_keys_missing_from_engine,
)
from microcosm.build.uk_runtime.national_frame import uk_time_period
from microcosm.build.uk_runtime.rfdr_area_layer import RFDR_COLUMN
from microcosm.build.uk_runtime.spi_support import (
    SPI_SYNTHETIC_SUPPORT_CHANNEL,
    support_channel_column,
)
from microcosm.build.uk_runtime.spine_council_tax import (
    COUNCIL_TAX_FRS_BILL_COLUMN,
    COUNCIL_TAX_LOCALISE_STAGE_NAME,
    UK_COUNCIL_TAX_LOCALISE_HOUSEHOLD_REWRITES,
    UK_COUNCIL_TAX_LOCALISE_PERSON_REWRITES,
    UKCouncilTaxLocaliseStageTransform,
    uk_council_tax_references,
)
from microcosm.build.uk_runtime.spine_geography import (
    AREA_BRMA_STAGE_NAME,
    ATOMIC_AREA_ASSIGN_STAGE_NAME,
    LOCAL_AUTHORITY_STAGE_NAME,
    RFDR_STAGE_NAME,
    SPI_COPY_AREAS_STAGE_NAME,
    UKAreaBRMAStageTransform,
    UKAtomicAreaAssignStageTransform,
    UKLocalAuthorityStageTransform,
    UKRFDRStageTransform,
    UKSPICopyAreasStageTransform,
    load_committed_brma_counts,
    load_committed_brma_layer,
)
from microcosm.build.uk_runtime.spine_private_rent import (
    PRIVATE_RENT_STAGE_NAME,
    UKPrivateRentStageTransform,
)
from microcosm.frame import Frame
from microcosm.frame.adapters.policyengine_uk import PolicyEngineUKEngine
from test_support.microcosm_build.uk_conditioned_support_fixtures import (
    toy_conditioned_support_payloads,
    toy_spine_frame,
    with_invented_support_channel,
)
from test_support.microcosm_build.uk_council_tax_fixtures import with_toy_council_tax

_SYSTEM = "atomic_area_system"
_CHANNEL = support_channel_column("household")


@dataclass
class _RecordingEngine:
    """The installed UK engine, keeping each call's frame and simulations,
    and the values it returned."""

    clones: int
    engine: PolicyEngineUKEngine = field(init=False)
    calls: list[tuple[Frame, int]] = field(default_factory=list)
    results: list[dict[str, np.ndarray]] = field(default_factory=list)
    country: str = "uk"

    def __post_init__(self) -> None:
        self.engine = PolicyEngineUKEngine(clones=self.clones)

    def materialize(self, frame, variables, period):
        self.calls.append((frame, self.engine.simulation_batches(frame)))
        values = self.engine.materialize(frame, variables, period)
        self.results.append(values)
        return values

    def materialize_sub_pool(self, frame, households, variables, period):
        # A declared sub-pool read: one simulation over the marked
        # households, under the adapter's guard (microcosm#1815).
        sub_pool, values = self.engine.materialize_sub_pool(
            frame, households, variables, period
        )
        self.calls.append((sub_pool, 1))
        self.results.append(values)
        return sub_pool, values


def _stage(name: str):
    return load_country_spec("uk").sources.stage_map()[name]


def _brmas(frame: Frame) -> pd.Series:
    household = frame.table("household")
    return pd.Series(
        household["brma"].to_numpy(dtype=object),
        index=household["household_id"].to_numpy(),
    )


def _frs_brma_draw(frame: Frame, clones: int, lha_category=None) -> pd.Series:
    """frs_brma's draw over ``frame``'s households, by household id, on
    ``lha_category`` for its benefit units: the installed engine's over the
    frame, unless the caller gives the values a sub-pool call returned."""

    if lha_category is None:
        lha_category = PolicyEngineUKEngine(clones=clones).materialize(
            frame, UK_BRMA_PREDICTORS, uk_time_period(frame)
        )[UK_BRMA_PREDICTORS[0]]
    household = frame.table("household")
    return pd.Series(
        draw_household_brmas(
            frame.table("person"),
            frame.table("benunit"),
            household,
            lha_category=lha_category,
            count_resource=load_brma_count_resource(),
        ),
        index=household["household_id"].to_numpy(),
    )


def _layer_brmas(frame: Frame, rows: np.ndarray) -> np.ndarray:
    """The area-to-BRMA layer's BRMA for the drawn areas at ``rows``."""

    household = frame.table("household").loc[rows]
    layer, _ = load_committed_brma_layer()
    brmas, _ = area_brmas(
        layer=layer,
        area_system=household[_SYSTEM].to_numpy(dtype=object),
        lsoa_code=household["lsoa_code"].to_numpy(dtype=object),
        oa_code=household["oa_code"].to_numpy(dtype=object),
        region=household["region"].to_numpy(dtype=object),
        brma=np.full(len(household), None, dtype=object),
    )
    return np.asarray(brmas, dtype=object)


def _with_engine_inputs(frame: Frame) -> Frame:
    """``frame`` with the few inputs the engine's dataset reads that the
    stand-in lacks, all invented: every person's age and
    ``months_since_last_birthday`` (an input the spine stores from its root
    on, which an engine call in batches refuses to compute over part of the
    pool), and each household's council tax, tenure and rent, which
    policyengine-uk's dataset uprating reads."""

    tables = {entity: frame.table(entity) for entity in frame.entities}
    person = tables["person"].copy()
    person["age"] = 20 + np.arange(len(person), dtype=np.int64) % 60
    person["months_since_last_birthday"] = 0.0
    tables["person"] = person
    household = tables["household"].copy()
    household["council_tax"] = 1_200.0
    household["tenure_type"] = "RENT_PRIVATELY"
    household["rent"] = 6_000.0
    tables["household"] = household
    return Frame(
        tables,
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


#: An invented annual private rent, the level of the engine-free private-rent
#: tests, at which every region's scale on the lists is inside the stage's
#: band.
_RENT = 14_000.0


def _housed(frame: Frame) -> Frame:
    """``frame`` with the housing spi_housing_shell would leave, invented:
    every household a private renter at ``_RENT`` a year, with one to four
    bedrooms in turn."""

    tables = {entity: frame.table(entity) for entity in frame.entities}
    household = tables["household"].copy()
    household["tenure_type"] = "RENT_PRIVATELY"
    household["rent"] = _RENT
    household["num_bedrooms"] = 1 + np.arange(len(household), dtype=np.int64) % 4
    tables["household"] = household
    return Frame(
        tables,
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


@pytest.fixture(scope="module", params=[1, 2], ids=lambda clones: f"K={clones}")
def run(request) -> dict[str, object]:
    """The stand-in through the area stages, area_brma, spi_copy_areas,
    private_rent on invented housing and council_tax_localise on invented
    council tax, each engine call recorded."""

    clones = request.param
    payloads = toy_conditioned_support_payloads()
    placed = _with_engine_inputs(toy_spine_frame(clones=clones))
    for transform in (
        UKAtomicAreaAssignStageTransform(
            stage=_stage(ATOMIC_AREA_ASSIGN_STAGE_NAME), supports=payloads
        ),
        UKLocalAuthorityStageTransform(stage=_stage(LOCAL_AUTHORITY_STAGE_NAME)),
        UKRFDRStageTransform(stage=_stage(RFDR_STAGE_NAME), supports=payloads),
    ):
        placed = transform(placed)
    brma_engine = _RecordingEngine(clones)
    brma = UKAreaBRMAStageTransform(
        stage=_stage(AREA_BRMA_STAGE_NAME), engine=brma_engine
    )(placed)
    copied = with_invented_support_channel(brma)
    copy_engine = _RecordingEngine(clones)
    copy_areas = UKSPICopyAreasStageTransform(
        stage=_stage(SPI_COPY_AREAS_STAGE_NAME), engine=copy_engine, supports=payloads
    )(copied)
    housed = _housed(copy_areas)
    rents = UKPrivateRentStageTransform(stage=_stage(PRIVATE_RENT_STAGE_NAME))
    rented = rents(housed)
    priced = with_toy_council_tax(rented)
    localiser = UKCouncilTaxLocaliseStageTransform(
        stage=_stage(COUNCIL_TAX_LOCALISE_STAGE_NAME), supports=payloads
    )
    return {
        "clones": clones,
        "placed": placed,
        "brma": brma,
        "brma_engine": brma_engine,
        "copied": copied,
        "copy_areas": copy_areas,
        "copy_engine": copy_engine,
        "housed": housed,
        "private_rent": rented,
        "private_rent_evidence": rents.checkpoint_metadata()["evidence"],
        "priced": priced,
        "localiser": localiser,
        "council_tax_localise": localiser(priced),
        "council_tax_evidence": localiser.checkpoint_metadata()["evidence"],
    }


def test_the_stand_in_holds_all_three_systems(run) -> None:
    systems = set(run["placed"].table("household")[_SYSTEM])
    assert systems == {
        "uk_ew_output_area_2021",
        "uk_scotland_output_area_2022",
        NI_SYSTEM,
    }, f"K={run['clones']}"


def test_every_local_authority_is_a_member_of_the_installed_engines_enum(
    run,
) -> None:
    for name in ("placed", "copy_areas"):
        keys = run[name].table("household")["local_authority"].tolist()
        missing = local_authority_keys_missing_from_engine(keys)
        assert missing == (), (
            f"After {name} at K={run['clones']}, {len(missing)} local_authority "
            "member(s) are not in the installed engine's enum."
        )


def test_area_brma_draws_northern_ireland_as_frs_brma_and_reads_the_layer(
    run,
) -> None:
    clones = run["clones"]
    ((_, simulations),) = run["brma_engine"].calls
    assert simulations == clones, f"area_brma's call at K={clones}"
    placed, brma = run["placed"], run["brma"]
    household = brma.table("household")
    northern_ireland = household[_SYSTEM].eq(NI_SYSTEM).to_numpy()
    assert northern_ireland.any() and not northern_ireland.all()
    # frs_brma's draw on the frame area_brma read, on the same engine's
    # LHA_category: the same keys, seed and salts for every household.
    reference = _frs_brma_draw(placed, clones)
    drawn = _brmas(brma)
    ids = household["household_id"].to_numpy()
    assert drawn.loc[ids[northern_ireland]].equals(
        reference.loc[ids[northern_ireland]]
    ), f"Northern Ireland's BRMAs at K={clones}"
    np.testing.assert_array_equal(
        drawn.loc[ids[~northern_ireland]].to_numpy(dtype=object),
        _layer_brmas(brma, ~northern_ireland),
        err_msg=f"Great Britain's BRMAs at K={clones}",
    )


def test_the_copy_stage_draws_northern_ireland_copies_on_one_engine_call(
    run,
) -> None:
    clones = run["clones"]
    copied, copy_areas = run["copied"], run["copy_areas"]
    household = copied.table("household")
    copies = household[_CHANNEL].eq(SPI_SYNTHETIC_SUPPORT_CHANNEL).to_numpy()
    northern_ireland = household[_SYSTEM].eq(NI_SYSTEM).to_numpy()
    assert (copies & northern_ireland).any() and (copies & ~northern_ireland).any()
    # One call, one simulation, over the Northern Ireland copies' households
    # alone, every clone's together.
    ((scratch, simulations),) = run["copy_engine"].calls
    assert simulations == 1, f"spi_copy_areas' call at K={clones}"
    ids = household["household_id"].to_numpy()
    assert set(scratch.table("household")["household_id"]) == set(
        ids[copies & northern_ireland]
    ), f"spi_copy_areas' call frame at K={clones}"
    # Each copy's BRMA is frs_brma's draw on that call's frame, on the
    # LHA_category the call returned for the copies' own benefit units.
    (returned,) = run["copy_engine"].results
    reference = _frs_brma_draw(scratch, clones, returned[UK_BRMA_PREDICTORS[0]])
    drawn = _brmas(copy_areas)
    copied_ids = ids[copies & northern_ireland]
    assert drawn.loc[copied_ids].equals(reference.loc[copied_ids]), (
        f"Northern Ireland copies' BRMAs at K={clones}"
    )
    # Great Britain's copies read the layer for the areas the stage drew them.
    rewritten = copy_areas.table("household")
    rows = (
        rewritten[_CHANNEL].eq(SPI_SYNTHETIC_SUPPORT_CHANNEL)
        & rewritten[_SYSTEM].ne(NI_SYSTEM)
    ).to_numpy()
    np.testing.assert_array_equal(
        rewritten.loc[rows, "brma"].to_numpy(dtype=object),
        _layer_brmas(copy_areas, rows),
        err_msg=f"Great Britain copies' BRMAs at K={clones}",
    )
    # Every other row keeps the BRMA area_brma gave it.
    base = ids[~copies]
    assert drawn.loc[base].equals(_brmas(run["brma"]).loc[base]), f"K={clones}"


def _copy_call_frame(run) -> Frame:
    """The frame spi_copy_areas cut its engine call's frame from: the frame it
    returns, with the BRMA and fuel-relief flag each row carried into the
    stage, since the stage writes those two after its call."""

    after = run["copy_areas"]
    before = run["copied"].table("household")
    household = after.table("household").copy()
    assert household.index.equals(before.index)
    for column in ("brma", RFDR_COLUMN):
        household[column] = before[column]
    tables = {entity: after.table(entity) for entity in after.entities}
    tables["household"] = household
    return Frame(
        tables,
        after.schema,
        {"household": after.weights_for("household")},
        after.strata,
        mass_log=after.mass_log,
        metadata=after.metadata,
    )


def test_the_copy_stages_sub_pool_call_gives_what_a_whole_frame_call_gives(
    run,
) -> None:
    """spi_copy_areas reads the Northern Ireland copies' LHA_category on one
    simulation over their households alone (C-9), as a declared sub-pool
    read: the adapter runs it as a batch of the whole frame, under the guard
    that judges every batched call (microcosm#1815), where before no guard
    judged it. This still holds the call to one over the whole frame the
    stage cut it from, which at K = 2 runs clone by clone: the copies'
    LHA_category, and the BRMAs frs_brma's draw gives them on it, are the
    same (microcosm#931)."""

    clones = run["clones"]
    ((scratch, _),) = run["copy_engine"].calls
    (sub_pool,) = run["copy_engine"].results
    whole = _copy_call_frame(run)
    household = whole.table("household")
    copies = (
        household["household_id"]
        .isin(scratch.table("household")["household_id"])
        .to_numpy()
    )
    # The call's frame is the whole frame's rows of those households, their
    # clone index among the columns.
    pd.testing.assert_frame_equal(
        household.loc[copies].set_index("household_id").sort_index().sort_index(axis=1),
        scratch.table("household")
        .set_index("household_id")
        .sort_index()
        .sort_index(axis=1),
        check_exact=True,
    )
    pooled_engine = _RecordingEngine(clones)
    pooled = pooled_engine.materialize(whole, UK_BRMA_PREDICTORS, uk_time_period(whole))
    ((_, simulations),) = pooled_engine.calls
    assert simulations == clones, f"The whole frame's call at K={clones}"
    (lha,) = UK_BRMA_PREDICTORS
    units = scratch.table("benunit")["benunit_id"].to_numpy()
    by_unit = pd.Series(
        np.asarray(pooled[lha], dtype=object),
        index=whole.table("benunit")["benunit_id"].to_numpy(),
    )
    assert by_unit.loc[units].equals(
        pd.Series(np.asarray(sub_pool[lha], dtype=object), index=units)
    ), f"Northern Ireland copies' {lha} at K={clones}"
    counts, _ = load_committed_brma_counts()
    drawn = draw_household_brmas(
        whole.table("person"),
        whole.table("benunit"),
        household.loc[copies],
        lha_category=pooled[lha],
        count_resource=counts,
        seed=UK_BRMA_DECLARED_SEEDS["brma"],
    )
    np.testing.assert_array_equal(
        np.asarray(drawn, dtype=object),
        _brmas(run["copy_areas"])
        .loc[household.loc[copies, "household_id"].to_numpy()]
        .to_numpy(dtype=object),
        err_msg=f"Northern Ireland copies' BRMAs at K={clones}",
    )


def test_private_rent_re_draws_great_britain_renters_on_the_stages_brmas(
    run,
) -> None:
    """Every Great Britain private renter, a household or its SPI copy, takes
    a rent of the list of the BRMA area_brma and spi_copy_areas gave it, on a
    full-scale spine; Northern Ireland's rents, and every other column, stay
    bit for bit."""

    clones = run["clones"]
    before = run["housed"].table("household")
    after = run["private_rent"].table("household")
    great_britain = before[_SYSTEM].ne(NI_SYSTEM).to_numpy()
    copies = before[_CHANNEL].eq(SPI_SYNTHETIC_SUPPORT_CHANNEL).to_numpy()
    assert (great_britain & copies).any() and (great_britain & ~copies).any()
    assert (~great_britain).any()
    # The BRMAs private_rent read are those area_brma and spi_copy_areas gave.
    assert before["brma"].equals(run["copy_areas"].table("household")["brma"])
    old = before["rent"].to_numpy(dtype=np.float64)
    new = after["rent"].to_numpy(dtype=np.float64)
    assert (new[great_britain] != old[great_britain]).all(), (
        f"Great Britain's private rents at K={clones}"
    )
    np.testing.assert_array_equal(
        new[~great_britain].view(np.int64),
        old[~great_britain].view(np.int64),
        err_msg=f"Northern Ireland's private rents at K={clones}",
    )
    pd.testing.assert_frame_equal(
        after.drop(columns="rent"), before.drop(columns="rent"), check_exact=True
    )
    evidence = run["private_rent_evidence"]
    assert evidence["clone_count"] == clones
    assert evidence["strict"] is True


_NORTHERN_IRELAND = "NORTHERN_IRELAND"
_REDUCTION = "council_tax_benefit_reported"
_REWRITTEN = ("council_tax", "council_tax_rebate")


def _bits(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).view(np.int64)


def test_council_tax_localise_prices_great_britain_and_leaves_northern_ireland(
    run,
) -> None:
    """council_tax_localise, run as the packaged spec declares it on the frame
    the area stages, the copy stage and the private rents left, with invented
    council tax, at the committed Band D (microcosm#931). Northern Ireland's
    households and their SPI copies keep their council tax, rebate and
    reduction bit for bit, and one reduction above its zero bill stays there.
    Every Great Britain row on a ratio path takes its bill times the ratio of
    its own draw cell, the SPI copies at L2 or L3 by their band (María's
    ruling of 2026-11-25), and some ratios differ from one;
    the statute rows are priced, every Great Britain reduction and rebate lies
    within the new bill, the kept bill is the paid bill from before the stage,
    and no other column moves."""

    clones = run["clones"]
    before, after = run["priced"], run["council_tax_localise"]
    household_before = before.table("household")
    household_after = after.table("household")
    person_before = before.table("person")
    person_after = after.table("person")
    northern_ireland = household_before["region"].eq(_NORTHERN_IRELAND).to_numpy()
    copies = household_before[_CHANNEL].eq(SPI_SYNTHETIC_SUPPORT_CHANNEL).to_numpy()
    assert (northern_ireland & copies).any() and (~northern_ireland & copies).any()
    assert (northern_ireland & ~copies).any() and (~northern_ireland & ~copies).any()

    # Northern Ireland, the copies of its households among its rows: bit for
    # bit.
    for column in _REWRITTEN:
        np.testing.assert_array_equal(
            _bits(household_after.loc[northern_ireland, column]),
            _bits(household_before.loc[northern_ireland, column]),
            err_msg=f"Northern Ireland's {column} at K={clones}",
        )
    regions = pd.Series(
        household_before["region"].to_numpy(dtype=object),
        index=household_before["household_id"].to_numpy(),
    )
    person_northern_ireland = (
        person_before["person_household_id"]
        .map(regions)
        .eq(_NORTHERN_IRELAND)
        .to_numpy()
    )
    np.testing.assert_array_equal(
        _bits(person_after.loc[person_northern_ireland, _REDUCTION]),
        _bits(person_before.loc[person_northern_ireland, _REDUCTION]),
        err_msg=f"Northern Ireland's {_REDUCTION} at K={clones}",
    )
    # No other column moves, and the kept bill is the only new one.
    pd.testing.assert_frame_equal(
        household_after.drop(columns=[*_REWRITTEN, COUNCIL_TAX_FRS_BILL_COLUMN]),
        household_before.drop(columns=list(_REWRITTEN)),
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        person_after.drop(columns=_REDUCTION),
        person_before.drop(columns=_REDUCTION),
        check_exact=True,
    )
    # The kept bill is WAS's paid bill from the columns before the rewrite.
    bill_before = household_before["council_tax"].to_numpy(dtype=np.float64)
    paid = np.maximum(
        bill_before - household_before["council_tax_rebate"].to_numpy(dtype=np.float64),
        0.0,
    )
    np.testing.assert_array_equal(
        _bits(household_after[COUNCIL_TAX_FRS_BILL_COLUMN]),
        _bits(paid),
        err_msg=f"The kept bill at K={clones}",
    )

    # Great Britain: each ratio row takes the ratio of its own draw cell.
    localiser = run["localiser"]
    references = uk_council_tax_references(
        household_before,
        definition=localiser.definition,
        supports=localiser.decoded_supports,
        band_d=localiser.band_d,
    )
    great_britain = ~northern_ireland
    assert np.array_equal(
        np.asarray(references.great_britain, dtype=bool), great_britain
    ), f"K={clones}"
    levels = np.asarray(references.levels, dtype=object)
    assert np.isin(levels[copies & great_britain], ("L2", "L3")).all(), f"K={clones}"
    provenance = household_before["council_tax_bill_provenance"].to_numpy(dtype=object)
    observed = household_before["council_tax_band_observed"].to_numpy(dtype=bool)
    statute = (
        great_britain
        & ~copies
        & np.isin(provenance, ["missing", "unknown_reduction"])
        & observed
    )
    ratio = great_britain & ~statute
    assert statute.any() and ratio.any(), f"K={clones}"
    ratios = np.asarray(references.ratios, dtype=np.float64)
    bill_after = household_after["council_tax"].to_numpy(dtype=np.float64)
    np.testing.assert_array_equal(
        _bits(bill_after[ratio]),
        _bits(ratios[ratio] * bill_before[ratio]),
        err_msg=f"Great Britain's ratio rows at K={clones}",
    )
    assert (ratios[ratio & ~copies] != 1.0).any(), f"K={clones}"
    assert (ratios[ratio & copies] != 1.0).any(), f"K={clones}"
    assert np.isfinite(bill_after).all() and (bill_after >= 0.0).all()

    # Every Great Britain reduction and rebate lies within the new bill.
    rebate_after = household_after["council_tax_rebate"].to_numpy(dtype=np.float64)
    assert (rebate_after[great_britain] <= bill_after[great_britain]).all(), (
        f"Great Britain's rebates at K={clones}"
    )
    bills = pd.Series(bill_after, index=household_after["household_id"].to_numpy())
    person_bill = (
        person_after["person_household_id"].map(bills).to_numpy(dtype=np.float64)
    )
    reduction_after = person_after[_REDUCTION].to_numpy(dtype=np.float64)
    assert (
        reduction_after[~person_northern_ireland]
        <= person_bill[~person_northern_ireland]
    ).all(), f"Great Britain's reductions at K={clones}"

    evidence = run["council_tax_evidence"]
    assert evidence["stage"] == COUNCIL_TAX_LOCALISE_STAGE_NAME
    assert evidence["clone_count"] == clones
    checks = evidence["checks"]
    for name in (
        "reduction_within_bill",
        "rebate_within_bill",
        "rebate_equals_reduction",
        "northern_ireland_unchanged",
    ):
        assert checks[name] is True, (name, clones)
    # An invented Northern Ireland reduction sits above its zero bill and is
    # not capped.
    assert checks["northern_ireland_reductions_within_bill"] is False


#: The scale of the invented home values: each row's home is worth this over
#: the row's weight.
_HOME_VALUE_SCALE = 2.0e8


def _owned(frame: Frame) -> Frame:
    """``frame`` with the inputs high_value_home_support reads that the
    stand-in lacks, as was_wealth and the regional property uprating would
    leave them, invented: every household an owner outright, its home worth
    more the less its row weighs. The stage's stratum is the top twentieth of
    each region's owner weight, so it takes a region's lightest rows wherever
    they weigh little enough against the region's owner weight: in Northern
    Ireland and in Great Britain at both clone counts."""

    tables = {entity: frame.table(entity) for entity in frame.entities}
    household = tables["household"].copy()
    weights = np.asarray(frame.weights_for("household").values, dtype=np.float64)
    household["tenure_type"] = "OWNED_OUTRIGHT"
    household["main_residence_value"] = _HOME_VALUE_SCALE / weights
    tables["household"] = household
    return Frame(
        tables,
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


@pytest.fixture(scope="module")
def high_value(run) -> dict[str, object]:
    """high_value_home_support, run as the packaged spec declares it at the
    committed Band D, on the frame council_tax_localise left with invented
    owners, its engine call recorded."""

    clones = run["clones"]
    owned = _owned(run["council_tax_localise"])
    engine = _RecordingEngine(clones)
    stage = UKHighValueHomeSupportStageTransform(
        stage=_stage(HIGH_VALUE_SUPPORT_STAGE_NAME),
        engine=engine,
        supports=toy_conditioned_support_payloads(),
    )
    return {
        "clones": clones,
        "owned": owned,
        "engine": engine,
        "high_value": stage(owned),
    }


def test_the_high_value_stage_draws_northern_ireland_copies_on_one_engine_call(
    high_value,
) -> None:
    """high_value_home_support places its copies as spi_copy_areas places its
    own: one engine call, of one simulation, over its Northern Ireland copies'
    households alone, every clone's together, and each such copy's BRMA
    frs_brma's draw on that call's frame. Great Britain's copies read the
    layer for their new areas, and every root and every household the stage
    left whole keeps the BRMA it carried in (microcosm#931)."""

    clones = high_value["clones"]
    after = high_value["high_value"]
    household = after.table("household")
    copies = household[HIGH_VALUE_SUPPORT_COPY_COLUMN].to_numpy(dtype=bool)
    northern_ireland = household[_SYSTEM].eq(NI_SYSTEM).to_numpy()
    assert (copies & northern_ireland).any() and (copies & ~northern_ireland).any(), (
        f"high_value_home_support's copies at K={clones}"
    )
    # One call, one simulation, over the Northern Ireland copies' households
    # alone: no Great Britain copy and no root.
    ((scratch, simulations),) = high_value["engine"].calls
    assert simulations == 1, f"high_value_home_support's call at K={clones}"
    ids = household["household_id"].to_numpy()
    copied_ids = ids[copies & northern_ireland]
    assert set(scratch.table("household")["household_id"]) == set(copied_ids), (
        f"high_value_home_support's call frame at K={clones}"
    )
    # Each copy's BRMA is frs_brma's draw on that call's frame, on the
    # LHA_category the call returned for the copies' own benefit units.
    (returned,) = high_value["engine"].results
    reference = _frs_brma_draw(scratch, clones, returned[UK_BRMA_PREDICTORS[0]])
    drawn = _brmas(after)
    assert drawn.loc[copied_ids].equals(reference.loc[copied_ids]), (
        f"Northern Ireland high-value copies' brma at K={clones}"
    )
    # Great Britain's copies read the layer for the areas the stage drew them.
    rows = copies & ~northern_ireland
    np.testing.assert_array_equal(
        household.loc[rows, "brma"].to_numpy(dtype=object),
        _layer_brmas(after, rows),
        err_msg=f"Great Britain high-value copies' brma at K={clones}",
    )
    # Every other row keeps the BRMA it carried into the stage.
    base = ids[~copies]
    assert drawn.loc[base].equals(_brmas(high_value["owned"]).loc[base]), (
        f"high_value_home_support's other rows' brma at K={clones}"
    )


#: The columns high_value_home_support writes after its engine call, by
#: entity: the BRMA and fuel-relief flag its placement writes last, then the
#: bill, rebate and reduction it rescales.
_HIGH_VALUE_AFTER_THE_CALL = {
    "household": ("brma", RFDR_COLUMN, *UK_COUNCIL_TAX_LOCALISE_HOUSEHOLD_REWRITES),
    "person": tuple(UK_COUNCIL_TAX_LOCALISE_PERSON_REWRITES),
}
_IDS = {"household": "household_id", "person": "person_id", "benunit": "benunit_id"}


def _high_value_call_frame(high_value) -> Frame:
    """The frame high_value_home_support cut its engine call's frame from: the
    frame it returns, with the columns it writes after its call as its split
    held them, each copy's its parent's. The split
    (``split_high_value_support_households`` on the frame the stage read)
    keeps its rows in the order the stage returns them."""

    after = high_value["high_value"]
    split = split_high_value_support_households(high_value["owned"]).frame
    tables = {entity: after.table(entity) for entity in after.entities}
    for entity, columns in _HIGH_VALUE_AFTER_THE_CALL.items():
        table = tables[entity].copy()
        before = split.table(entity)
        assert table.index.equals(before.index), entity
        assert table[_IDS[entity]].equals(before[_IDS[entity]]), entity
        for column in columns:
            table[column] = before[column]
        tables[entity] = table
    return Frame(
        tables,
        after.schema,
        {"household": after.weights_for("household")},
        after.strata,
        mass_log=after.mass_log,
        metadata=after.metadata,
    )


def test_the_high_value_stages_sub_pool_call_gives_what_a_whole_frame_call_gives(
    high_value,
) -> None:
    """high_value_home_support reads its Northern Ireland copies'
    LHA_category on one simulation over their households alone, as
    spi_copy_areas reads its copies' (C-9), but later in the spine, on a
    frame that also carries home values and localised council tax. The
    call is a declared sub-pool read, which the adapter's population guard
    judges as it judges a batch (microcosm#1815). This holds it to one over
    the whole frame the stage cut it from, which at K = 2 runs clone by
    clone: the copies' LHA_category, and the BRMAs frs_brma's draw gives
    them on it, are the same (microcosm#931)."""

    clones = high_value["clones"]
    ((scratch, _),) = high_value["engine"].calls
    (sub_pool,) = high_value["engine"].results
    whole = _high_value_call_frame(high_value)
    household = whole.table("household")
    person = whole.table("person")
    benunit = whole.table("benunit")
    households = set(scratch.table("household")["household_id"])
    copies = household["household_id"].isin(households).to_numpy()
    members = person["person_household_id"].isin(households).to_numpy()
    units = (
        benunit["benunit_id"]
        .isin(set(person.loc[members, "person_benunit_id"]))
        .to_numpy()
    )
    # The call's frame is the whole frame's rows of those households, their
    # persons and their benefit units.
    for entity, table, rows in (
        ("household", household, copies),
        ("person", person, members),
        ("benunit", benunit, units),
    ):
        key = _IDS[entity]
        pd.testing.assert_frame_equal(
            table.loc[rows].set_index(key).sort_index().sort_index(axis=1),
            scratch.table(entity).set_index(key).sort_index().sort_index(axis=1),
            check_exact=True,
            obj=f"high_value_home_support's call frame, {entity} table, K={clones}",
        )
    pooled_engine = _RecordingEngine(clones)
    pooled = pooled_engine.materialize(whole, UK_BRMA_PREDICTORS, uk_time_period(whole))
    ((_, simulations),) = pooled_engine.calls
    assert simulations == clones, f"The whole frame's call at K={clones}"
    (lha,) = UK_BRMA_PREDICTORS
    unit_ids = scratch.table("benunit")["benunit_id"].to_numpy()
    by_unit = pd.Series(
        np.asarray(pooled[lha], dtype=object),
        index=benunit["benunit_id"].to_numpy(),
    )
    assert by_unit.loc[unit_ids].equals(
        pd.Series(np.asarray(sub_pool[lha], dtype=object), index=unit_ids)
    ), f"Northern Ireland high-value copies' {lha} at K={clones}"
    counts, _ = load_committed_brma_counts()
    drawn = draw_household_brmas(
        person,
        benunit,
        household.loc[copies],
        lha_category=pooled[lha],
        count_resource=counts,
        seed=UK_BRMA_DECLARED_SEEDS["brma"],
    )
    np.testing.assert_array_equal(
        np.asarray(drawn, dtype=object),
        _brmas(high_value["high_value"])
        .loc[household.loc[copies, "household_id"].to_numpy()]
        .to_numpy(dtype=object),
        err_msg=f"Northern Ireland high-value copies' brma at K={clones}",
    )
