"""The clone-first spine nests, stage by stage (microcosm#931, O10).

Invented households go through the real geographic expansion (G1,
``geographic_expand``), then the SPI support channel (``spi_support_channel``),
the SPI income band donors (``spi_income_band_donors``) and the CGT support
split (``cgt_support_split``), each run by its stage transform under the
packaged stage declaration, G1's included. Other invented households go
through G1, then frs_take_up and frs_person_draws, the same way. Each frame
runs at K = 1, 2, 3, 7 and 15 geographic clones; they are small, so K = 15
takes well under a second. Each K is held to K = 1:

- **Reported first:** ``spi_income_band_donors``' mass scale at K = 1 and at
  each K. Each clone takes the scale its own regions allow (microcosm#1815),
  so clone 0's weights nest on K = 1's whatever the other clones' scales
  are. On this frame every clone's is one, and the test asserts it.
- **Exact:**
  - clone 0 of G1's output is the one-clone frame, ids and G1's columns
    included;
  - clone 0 of frs_take_up's and of frs_person_draws' output is the one-clone
    frame. Their anchored residual and apprentice walk count within each
    clone, and every other draw of the two is keyed on the row's own id. The
    walk compares weights summed in draw order, which dividing by K scales
    exactly at K = 2; on this frame it stops far from any near-tie, so it is
    exact at every K. Counted once over every clone instead, each of the
    four draws would move clone 0 at some K;
  - ``spi_support_channel`` copies, and ``spi_income_band_donors`` seats,
    K = 1's households in clone 0;
  - every table of every frame carries its clone index with exactly K values,
    and every copy carries its parent's.
- **K x each clone-0 weight against K = 1's**, at G1, ``spi_support_channel``
  and ``spi_income_band_donors``:
  - Rows an exact-total correction moved, at K or at K = 1, are within
    ``rows x K x 2.2e-16`` of K = 1's, relative. ``rows`` counts the one-clone
    frame's households at that stage.
  - At ``spi_income_band_donors``, the other incumbents of a funding stratum
    whose mass after ``spi_support_channel`` holds a moved row are within one
    ulp per weight-setting step on their two paths (:data:`_STEP_ULPS`) at
    every K: the stratum's funding factor reads that mass, so they need not
    be bitwise at K = 2.
  - Every other row is bitwise at K = 2, a power of two, which scales every
    operation exactly.
  - At K = 3, 7 and 15, every other row is within one ulp where the 1/K split
    is its weight's only rounding. Elsewhere it is within one ulp per
    weight-setting step on its two paths (:data:`_STEP_ULPS`).
- **``cgt_support_split``, approximately only:**
  - The walk can stop inside a household's clones.
  - Ties are keyed per row (since cca9a16a6), so clone 0 need not win them.
  - The K-ulp snap can count one copy fewer.
  - Rule B's exact-total correction moves at most one row, by the corrected
    rows' tolerance. On the CGT nesting scenario it lands on a copy at 7 and 13
    clones, by less than 1e-12 (the last test, through G1).
  - What does nest is each household's family mass and the divided band's
    copy counts.
- **The stand-in:** G1's output is ``clone_first_frame``'s on the stand-in's
  columns, ids and weights, so the tests written on the stand-in hold for G1.
- **The draws behind the clones:** frs_take_up, frs_person_draws and
  frs_household_draws run on every clone, after G1. On the stand-in at K = 3,
  each take-up flag's population support and distinct values, and the
  apprentice draw's population, eligible and flagged supports and whether it
  is cap-bound, are K = 1's: the stages count support in true source
  households and distinct values in clone 0's rows, clone 0 walks as one
  clone, and the cap bound compares sums over every clone that are one
  clone's to rounding. The shares are left out, since each clone draws its
  own flags on its own ids, and so are the targets: most are contract rates,
  but the weighted means (the Scottish Child Payment's and Universal Credit
  childcare's) are summed over K times the rows and are K = 1's only to
  rounding. The extended hours are certain, so the under-two usage
  population follows no draw.

Invented values only. Assertion messages give K, stages, counts and booleans,
never a weight or an id.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from importlib.resources import files
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.stochastic_assignment import (
    assign_binary_with_anchored_residual,
    stable_identity_uniforms,
)
from microcosm.build.uk_runtime import (
    cgt_support,
    frs_person_draws,
    frs_take_up,
    spi_band_donors,
    spi_support,
)
from microcosm.build.uk_runtime.cgt_imputation import (
    UK_CGT_INVESTABLE_WEALTH_COLUMNS,
    UK_CGT_TAXABLE_INCOME_PROXY_COMPONENTS,
)
from microcosm.build.uk_runtime.cgt_support import (
    CGT_SUPPORT_COPIES_COLUMN,
    CGT_SUPPORT_COPY_INDEX_COLUMN,
    CGT_SUPPORT_MAXIMUM_COPY_WEIGHT,
    CGT_SUPPORT_SPLIT_STAGE_NAME,
    HOUSEHOLD_IS_CGT_SUPPORT_COPY,
    UKCGTSupportSplitStageTransform,
    cgt_support_income_band,
)
from microcosm.build.uk_runtime.frs_person_draws import (
    APPRENTICE_EMPLOYEE_STATUSES,
    APPRENTICE_EXCLUDED_FLAG,
    APPRENTICE_MAX_AGE_EXCLUSIVE,
    APPRENTICE_MIN_AGE,
    APPRENTICE_OUTPUT,
    UKFRSPersonDrawsStageTransform,
    derive_is_apprentice,
    uk_person_household_weights,
)
from microcosm.build.uk_runtime.frs_take_up import (
    UKFRSTakeUpStageTransform,
    aggregate_person_reported_to_benunit,
    take_up_signal_outputs,
    uc_age_eligible_benunits,
    uk_take_up_signal_receipt,
)
from microcosm.build.uk_runtime.geographic_clones import ladder_clone_index_column
from microcosm.build.uk_runtime.geographic_expand import (
    GEOGRAPHIC_EXPAND_STAGE_NAME,
    UK_GEOGRAPHIC_EXPAND_OUTPUT_COLUMNS,
    UKGeographicExpandStageTransform,
    expand_uk_geographic_clones,
)
from microcosm.build.uk_runtime.national_frame import (
    UK_NATIONAL_SCHEMA,
    uk_national_frame,
)
from microcosm.build.uk_runtime.property_purchases import (
    MAIN_RESIDENCE_FLAG_COLUMNS,
    MAIN_RESIDENCE_RATE_COLUMNS,
    PROPERTY_PURCHASES_OUTPUT_COLUMNS,
)
from microcosm.build.uk_runtime.receipt_counts import (
    UK_BELOW_TEN_BAND,
    own_source_households,
    support_band,
)
from microcosm.build.uk_runtime.spi_band_donors import (
    HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR,
    PERSON_IS_SPI_INCOME_BAND_CARRIER,
    SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN,
    UK_SPI_INCOME_BAND_DONORS_STAGE_NAME,
    UKSPIIncomeBandDonorStageTransform,
)
from microcosm.build.uk_runtime.spi_income import (
    SPI_DONOR_REQUIRED_COLUMNS,
    SPI_RECIPIENT_ROLE_COLUMN,
    SPIDonorAgeModel,
)
from microcosm.build.uk_runtime.spi_spine import UKSPISupportChannelStageTransform
from microcosm.build.uk_runtime.spi_support import (
    BASE_FRS_SUPPORT_CHANNEL,
    SPI_SYNTHETIC_SUPPORT_CHANNEL,
    UK_SPI_SUPPORT_STAGE_NAME,
    support_channel_column,
    support_clone_index_column,
    support_source_id_column,
)
from microcosm.frame import Frame, WeightKind
from microcosm.frame.concepts import SOURCE_HOUSEHOLD_ID_COLUMN
from test_support.microcosm_build.uk_cgt_support import (
    BAND_INCOMES,
    NESTING_INCOMES,
    NESTING_TOP_CELLS,
    NESTING_WEALTH,
    NESTING_WEIGHTS,
    PARAMETERS,
    support_distribution,
    support_frame,
)
from test_support.microcosm_build.uk_clone_first_frames import (
    base_id_tables,
    clone_first_frame,
)
from test_support.microcosm_build.uk_frs_stochastic import _POLICY, _Contract

G1 = GEOGRAPHIC_EXPAND_STAGE_NAME
SPI = UK_SPI_SUPPORT_STAGE_NAME
DONORS = UK_SPI_INCOME_BAND_DONORS_STAGE_NAME
CGT = CGT_SUPPORT_SPLIT_STAGE_NAME
TAKE_UP = "frs_take_up"
PERSON_DRAWS = "frs_person_draws"
HOUSEHOLD_DRAWS = "frs_household_draws"


def _roster() -> tuple[str, ...]:
    """The packaged roster's stage names, in order, read from
    source_stages.json in Python: names only, never a stage's notes."""

    roster = json.loads(
        files("microcosm.build.uk")
        .joinpath("source_stages.json")
        .read_text(encoding="utf-8")
    )
    return tuple(str(stage["stage"]) for stage in roster["stages"])


#: The packaged roster, and its stages after geographic_expand, the ones that
#: run on every clone, in its order (microcosm#931). The run lists below are
#: read off it, and every post-clone stage is classified in
#: :data:`_NESTING_HELD`, so a stage the roster gains fails
#: test_every_post_clone_stage_says_where_its_clone_zero_is_held until it is.
_ROSTER = _roster()
_POST_CLONE_STAGES = _ROSTER[_ROSTER.index(G1) + 1 :]


def _in_roster_order(*stages: str) -> tuple[str, ...]:
    """``stages`` in the roster's order, each one the roster declares."""

    missing = sorted(set(stages) - set(_ROSTER))
    assert not missing, f"Stages the packaged roster does not declare: {missing}."
    return tuple(stage for stage in _ROSTER if stage in stages)


#: The stages each frame goes through, in spine order.
_STAGES = _in_roster_order(G1, SPI, DONORS, CGT)
#: The stages whose clone-0 weights are held to K = 1's row by row.
_WEIGHED_STAGES = _in_roster_order(G1, SPI, DONORS)
#: Where each post-clone stage's clone 0 is held to the one-clone run before
#: merge, by stage, in the roster's order (microcosm#931).
_IN_THE_PREFIX = (
    "exactly, every column, through the spine graph's engine-free prefix at "
    "two clones (test_uk_clone_first_spine_prefix.py)"
)
_FRAME_HERE = "exactly, every column, at K = 2, 3, 7 and 15, in this module"
_COPIES_HERE = (
    "its copies or seats exactly and its weights to the stated ulps, at K = 2, "
    "3, 7 and 15, in this module"
)
_APPROXIMATELY_HERE = (
    "approximately (family masses and copy counts), at K = 2, 3, 7 and 15, in "
    "this module"
)
_RECEIPT_HERE = "its receipt's K-invariant counts at K = 3, in this module"
_AFTER_MERGE = (
    "only after merge: test_h2_clone_first.py runs every stage at four clones "
    "through the engine"
)
_FLAGS_AT_TWO_CLONES = (
    "exactly on equal inputs, its flags at K = 2, in "
    "test_uk_uc_housing_costs_claim.py; in a spine its inputs come through stages "
    "that nest only in distribution"
)
_SHARES_AT_TWO_CLONES = (
    "only in distribution: the pool's and each clone's shares below each probe "
    "at K = 2, in test_uk_uc_new_claimant_draw.py; clone 0 is not the one-clone "
    "draw, since the draw ranks every clone's units together"
)
_NESTING_HELD: Mapping[str, str] = {
    **dict.fromkeys(
        ("geographic_identity", "atomic_area_assign", "local_authority", "rfdr"),
        _IN_THE_PREFIX,
    ),
    TAKE_UP: _FRAME_HERE,
    PERSON_DRAWS: _FRAME_HERE,
    HOUSEHOLD_DRAWS: _RECEIPT_HERE,
    "area_brma": _AFTER_MERGE,
    SPI: _COPIES_HERE,
    DONORS: _COPIES_HERE,
    **dict.fromkeys(
        (
            "hmrc_spi_income_spine",
            "company_cars",
            "spi_employment_shell",
            "aps_occupation",
            "spi_housing_shell",
            "spi_copy_areas",
            "private_rent",
            "council_tax_localise",
            "was_wealth",
            "was_lisa",
            "regional_property_uprating",
            "high_value_home_support",
            "property_components",
            "property_purchases",
            "nts_bus_travel",
            "lcfs_consumption",
            "etb_vat",
            "etb_services",
            "uc_reporter_redraw",
            "spi_benefit_coherence",
            "uc_capital_coherence",
            "uc_limited_capability",
        ),
        _AFTER_MERGE,
    ),
    # main's housing costs claim (B1 of microcosm#1710).
    "uc_housing_costs_claim": _FLAGS_AT_TWO_CLONES,
    **dict.fromkeys(
        (
            "uc_take_up",
            "uc_legacy_closure_take_up",
            "pension_credit_take_up",
            # The TV licence draw (microcosm#2040).
            "tv_licence_holding",
            "child_benefit_take_up",
            "uc_deduction_attributes",
        ),
        _AFTER_MERGE,
    ),
    CGT: _APPROXIMATELY_HERE,
    **dict.fromkeys(
        (
            "cgt_incidence_clone",
            "hmrc_cgt_gains_spine",
            "cgt_incidence_anchor",
            "cgt_residential_split",
            "hmrc_cgt_asset_type_spine",
            "salary_sacrifice",
            "carers_allowance_take_up",
            "student_loans",
            "childcare_copy_take_up",
            "private_school_attendance",
            "isa_subscriptions",
            "pip_points",
            "trading_allowance_receipts",
        ),
        _AFTER_MERGE,
    ),
    # main's new-claimant draw (microcosm#1687), the roster's last.
    "uc_new_claimant_draw": _SHARES_AT_TWO_CLONES,
}
#: The clone counts held to one clone: the plan's 2, 3 and 7, and a K = 15 on
#: the same small frame.
_CLONE_COUNTS = (2, 3, 7, 15)
#: Machine epsilon, the 2.2e-16 of the corrected rows' tolerance.
_EPSILON = float(np.finfo(np.float64).eps)
#: The ulps an uncorrected row may move at a K that is not a power of two,
#: where something besides the 1/K split rounds its weight: one per
#: weight-setting step on its two paths. At K, a row passes through the split
#: and each stage up to this one; at one clone, through those stages. So a
#: row of ``spi_support_channel`` passes 2 + 1 steps and one of
#: ``spi_income_band_donors`` 3 + 2. One ulp holds only where the split alone
#: rounds (:func:`_split_only`). Elsewhere the rounding repeats at K and at
#: one clone: ``spi_support_channel``'s pension-age share (0.8 kept, 0.2
#: moved) and its strata's mass sums, and ``spi_income_band_donors``' funding
#: factors, each computed from a stratum's summed mass.
#: ``spi_income_band_donors``' budget also holds, at every K, the incumbents
#: of a stratum whose mass holds a corrected row
#: (:func:`_in_a_reached_stratum`).
_STEP_ULPS = {G1: 1, SPI: 3, DONORS: 5}

# --- the invented frame -----------------------------------------------------------

_HOUSEHOLDS = 90
_PERIOD = "2024"
#: Invented design weights' seed (:func:`_design_weights`). The test asserts
#: the premise this seed gives, that ``spi_support_channel``'s and
#: ``spi_income_band_donors``' exact-total corrections both move a row of the
#: one-clone frame, so the corrected rows' class is exercised.
_WEIGHT_SEED = 11
#: Given to ``spi_support_channel``, so no engine is needed.
_STATE_PENSION_AGE = 66
#: ``spi_support_channel``'s declared count times this is the share's expected
#: copies: half of the frame's households, so every clone's region and
#: pension-age strata keep copies at K = 15.
_SAMPLE_FRACTION = 0.0045
#: The invented tape's two regions.
_REGIONS = ("SOUTH_EAST", "LONDON")
#: The Table 3 income band of each household's oldest adult, by its pay.
_CGT_BANDS = (0, 37_700, 50_000)
#: Invented taxpayers per reserved band (GBP 200,000 and up).
_BAND_TAXPAYERS = {
    200_000: 300_000.0,
    500_000: 60_000.0,
    1_000_000: 20_000.0,
    2_000_000: 10_000.0,
}
#: The invented Table 3 joint asks band 0 for far more than its pool, so its
#: whole pool is divided at every K; asks band 37,700 for 2 x 1.25 x 1,000 =
#: 2,500, which the walk crosses partway; and asks band 50,000 for nothing.
_EXHAUSTED_BAND = 0
_CROSSING_BAND = 37_700
_CGT_TOP_CELLS = {_EXHAUSTED_BAND: {250_000: 1e9}, _CROSSING_BAND: {250_000: 1_000.0}}
#: The invented tape's pay at each of its six total-income levels: two below
#: GBP 200,000, then one in each reserved band.
_TAPE_PAY = (30_000.0, 80_000.0, 260_000.0, 620_000.0, 1_300_000.0, 2_600_000.0)


def _design_weights(seed: int, low: float, high: float, size: int) -> np.ndarray:
    """Invented design weights, uniform on ``[low, high)``, the same on every
    platform. ``Generator.uniform`` computes ``low + (high - low) * u`` in C,
    which a compiler may fuse into one rounding (it does on arm64 macOS), so
    its last bits, and with them which rows an exact-total correction moves,
    differ by platform. NumPy's ufuncs round the product and the sum apart on
    every platform."""

    return low + (high - low) * np.random.default_rng(seed).random(size)


def _base_frame() -> Frame:
    """Invented FRS-shaped households with what ``spi_support_channel``,
    ``spi_income_band_donors`` and ``cgt_support_split`` read, and no lineage.

    - **Ids** are ``base_id_tables``': sernums 1 to 90, with one to four people
      in one or two benefit units.
    - **Members.** The first member is the oldest adult. In every third
      household they are 70, so ``spi_support_channel`` has pension-age strata
      in both regions. Elsewhere they are 45 to 54, the tape's age band, so
      ``spi_income_band_donors`` has candidates in every clone. The second
      member is a 44-year-old adult, the rest are children, and the first two
      are claimants or partners.
    - **Bands and wealth.** The first member's pay puts the household in one of
      three Table 3 income bands. Each household has wealth of its own, so in
      ``cgt_support_split``'s walk only a household's own clones and copies
      tie.
    """

    tables = base_id_tables(_HOUSEHOLDS)
    household = tables.household[["household_id"]].copy()
    sernum = household["household_id"].to_numpy()
    household["region"] = np.asarray(_REGIONS)[sernum % 2]
    for column in UK_CGT_INVESTABLE_WEALTH_COLUMNS:
        household[column] = 0.0
    household[UK_CGT_INVESTABLE_WEALTH_COLUMNS[0]] = (
        1_000.0 * ((37 * sernum) % 101) + sernum
    )
    person = tables.person.copy()
    member = person["person_id"].to_numpy() % 1_000
    owner = person["person_household_id"].to_numpy()
    person["age"] = np.where(
        member == 1,
        np.where(owner % 3 == 1, 70, 45 + owner % 10),
        np.where(member == 2, 44, 9),
    ).astype("int64")
    person["gender"] = np.where((owner + member) % 2 == 0, "MALE", "FEMALE")
    person[SPI_RECIPIENT_ROLE_COLUMN] = member <= 2
    for column in UK_CGT_TAXABLE_INCOME_PROXY_COMPONENTS:
        person[column] = 0.0
    pay = [BAND_INCOMES[_CGT_BANDS[(sernum // 6) % 3]] for sernum in owner.tolist()]
    person["employment_income"] = np.where(member == 1, pay, 0.0)
    return uk_national_frame(
        person=person,
        benunit=tables.benunit,
        household=household,
        household_weights=_design_weights(_WEIGHT_SEED, 200.0, 900.0, _HOUSEHOLDS),
        time_period=_PERIOD,
        weight_kind=WeightKind.DESIGN,
    )


def _tape() -> pd.DataFrame:
    """An invented SPI tape: 480 records over six total-income levels, both
    sexes and both of the frame's regions, all in age band 45 to 54
    (AGERANGE 4), with pay their main income. So every reserved band has tape
    mass in every cell the frame's candidates fill."""

    rng = np.random.default_rng(0)
    records = []
    for index in range(480):
        record = dict.fromkeys(SPI_DONOR_REQUIRED_COLUMNS, 0.0)
        pay = _TAPE_PAY[index % 6]
        record.update(
            {
                "SEX": float(1 + (index // 6) % 2),
                "FACT": float(rng.integers(40, 80)),
                # GORCODE 7 is London, 8 the South East.
                "GORCODE": float(7 if (index // 12) % 2 == 0 else 8),
                "AGERANGE": 4.0,
                "PAY": pay,
                "DIVIDENDS": 0.05 * pay,
                "INCBBS": 0.01 * pay,
                "MAINSRCE": 1.0,
            }
        )
        record["TEI"] = record["PAY"]
        record["TII"] = record["DIVIDENDS"] + record["INCBBS"]
        record["TI"] = record["TEI"] + record["TII"]
        records.append(record)
    return pd.DataFrame(records)


def _age_model() -> SPIDonorAgeModel:
    """A flat single-year population, so the engine-free lane needs no engine."""

    return SPIDonorAgeModel(
        populations={
            (sex, age): 100.0 for sex in ("MALE", "FEMALE") for age in range(91)
        },
        state_pension_age=_STATE_PENSION_AGE,
        source="fixture",
    )


def _packaged_stage(name: str) -> SourceStageSpec:
    spec = load_country_spec("uk")
    assert spec.sources is not None
    return spec.sources.stage_map()[name]


def _cgt_transform(top_cells) -> UKCGTSupportSplitStageTransform:
    return UKCGTSupportSplitStageTransform(
        stage=_packaged_stage(CGT),
        distribution=support_distribution(top_cells),
        parameters=PARAMETERS,
    )


# --- the runs ---------------------------------------------------------------------

#: Each stage's exact-total correction. The runs record the weights each is
#: handed, so the rows it moved are where the stage's output differs from them.
_CORRECTIONS = {
    SPI: (spi_support, "_importance_weights_with_exact_total"),
    DONORS: (spi_band_donors, "_exact_incumbent_total"),
    CGT: (cgt_support, "_exact_support_weights"),
}


@dataclass(frozen=True)
class _Run:
    """One clone count's frames, each stage's result, and the rows each
    stage's exact-total correction moved, by household id."""

    clones: int
    frames: Mapping[str, Frame]
    results: Mapping[str, object]
    moved: Mapping[str, frozenset[int]]
    uncorrected: Mapping[str, pd.Series]


def _recording(function: Callable, calls: list[np.ndarray]) -> Callable:
    def recorded(values, *args, **kwargs):
        calls.append(np.array(values, dtype=float, copy=True))
        return function(values, *args, **kwargs)

    return recorded


def _run(base: Frame, clones: int, handed: Mapping[str, list[np.ndarray]]) -> _Run:
    transforms = {
        G1: UKGeographicExpandStageTransform(_packaged_stage(G1), clones=clones),
        SPI: UKSPISupportChannelStageTransform(
            stage=_packaged_stage(SPI),
            sample_fraction=_SAMPLE_FRACTION,
            state_pension_age=_STATE_PENSION_AGE,
        ),
        DONORS: UKSPIIncomeBandDonorStageTransform(
            "invented.tab",
            stage=_packaged_stage(DONORS),
            donor_table=_tape(),
            band_taxpayers=_BAND_TAXPAYERS,
            age_model=_age_model(),
        ),
        CGT: _cgt_transform(_CGT_TOP_CELLS),
    }
    frames: dict[str, Frame] = {}
    results: dict[str, object] = {}
    moved: dict[str, frozenset[int]] = {}
    uncorrected: dict[str, pd.Series] = {}
    frame = base
    for stage, transform in transforms.items():
        for calls in handed.values():
            calls.clear()
        frame = transform(frame)
        frames[stage], results[stage] = frame, transform.last_result
        if stage not in handed:
            continue
        calls = handed[stage]
        assert len(calls) == 1, f"{stage} corrected its total {len(calls)} times."
        ids = frame.table("household")["household_id"].to_numpy()
        weights = np.asarray(frame.weights_for("household").values, dtype=float)
        moved[stage] = frozenset(ids[weights != calls[0]].tolist())
        uncorrected[stage] = pd.Series(calls[0], index=ids)
    return _Run(clones, frames, results, moved, uncorrected)


@pytest.fixture(scope="module")
def runs() -> dict[int, _Run]:
    """The invented frame through G1, ``spi_support_channel``,
    ``spi_income_band_donors`` and ``cgt_support_split`` at K = 1 and at every
    K of :data:`_CLONE_COUNTS`, each exact-total correction recorded."""

    handed: dict[str, list[np.ndarray]] = {stage: [] for stage in _CORRECTIONS}
    with pytest.MonkeyPatch.context() as patch:
        for stage, (module, name) in _CORRECTIONS.items():
            patch.setattr(
                module, name, _recording(getattr(module, name), handed[stage])
            )
        base = _base_frame()
        return {clones: _run(base, clones, handed) for clones in (1, *_CLONE_COUNTS)}


# --- helpers ------------------------------------------------------------------------


def _weights(frame: Frame) -> pd.Series:
    return pd.Series(
        np.asarray(frame.weights_for("household").values, dtype=float),
        index=frame.table("household")["household_id"].to_numpy(),
    )


def _clone_zero_ids(frame: Frame) -> set[int]:
    household = frame.table("household")
    index = household[ladder_clone_index_column("household")]
    return set(household.loc[index.eq(0), "household_id"].tolist())


def _mass_scale_report(runs: Mapping[int, _Run]) -> str:
    """``spi_income_band_donors``' mass scale at each K, as booleans: equal to
    K = 1's, and one."""

    one = runs[1].results[DONORS].mass_scale
    return "spi_income_band_donors' mass scale: " + "; ".join(
        f"K={clones} equal to K=1's {run.results[DONORS].mass_scale == one}, "
        f"one {run.results[DONORS].mass_scale == 1.0}"
        for clones, run in runs.items()
    )


def _funding_strata(frame: Frame) -> dict[int, str]:
    """Each household's funding stratum in ``spi_income_band_donors`` (its
    region within its clone), as the stage labels it."""

    household = frame.table("household")
    labels = spi_band_donors._funding_strata(household)
    return dict(zip(household["household_id"].tolist(), labels.tolist(), strict=True))


def _reached(one: _Run, many: _Run, stage: str) -> frozenset[int]:
    """The one-clone households an exact-total correction moved by
    ``stage``, at this stage or an earlier one, at one clone or in clone 0
    at K."""

    done = _STAGES[1 : _STAGES.index(stage) + 1]
    return frozenset(
        household_id
        for run in (one, many)
        for earlier in done
        for household_id in run.moved[earlier]
    )


def _in_a_reached_stratum(one: _Run, many: _Run, stage: str) -> frozenset[int]:
    """From ``spi_income_band_donors`` on, the one-clone incumbents of a
    funding stratum whose mass after ``spi_support_channel`` holds a row
    ``spi_support_channel``'s correction moved, at one clone or at K, that no
    correction moved themselves (:func:`_reached`).

    The stratum's funding factor reads that mass, so their weights need not
    be bitwise at K = 2; the factor rounds once at K and once at one clone,
    within the stage's step budget. A donor's weight reads no stratum while
    the mass scale is one.
    """

    if stage != DONORS:
        return frozenset()
    hit = set()
    for run in (one, many):
        strata = _funding_strata(run.frames[SPI])
        hit |= {strata[household_id] for household_id in run.moved[SPI]}
    household = one.frames[DONORS].table("household")
    labels = _funding_strata(one.frames[DONORS])
    incumbents = household.loc[
        ~household[HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR], "household_id"
    ]
    reached = _reached(one, many, stage)
    return frozenset(
        household_id
        for household_id in incumbents.tolist()
        if labels[household_id] in hit and household_id not in reached
    )


def _split_only(one: _Run, stage: str) -> frozenset[int]:
    """The one-clone households whose weight at K is K = 1's over K through
    the 1/K split's one rounding, every later step exact.

    - At G1, every household.
    - At ``spi_support_channel``, the base households without a member at or
      over State Pension age, whose share of 0.5 halves exactly.
    - At ``spi_income_band_donors``, the donors, whose planned weight over K
      is scaled by a mass scale of one.
    """

    frame = one.frames[stage]
    household = frame.table("household")
    ids = household["household_id"]
    if stage == G1:
        return frozenset(ids.tolist())
    if stage == SPI:
        person = frame.table("person")
        pension_age = person.loc[
            person["age"] >= _STATE_PENSION_AGE, "person_household_id"
        ]
        base = household[support_channel_column("household")].eq(
            BASE_FRS_SUPPORT_CHANNEL
        )
        return frozenset(ids[base & ~ids.isin(set(pension_age))].tolist())
    return frozenset(ids[household[HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR]].tolist())


def _clone_index_problems(frame: Frame, clones: int) -> list[str]:
    """Where ``frame`` breaks the clone-index invariant: a table without its
    index, an index of another dtype or other values than exactly 0 to K - 1,
    and members whose index is not their household's and benefit unit's."""

    problems = []
    for entity in UK_NATIONAL_SCHEMA.entities:
        column = ladder_clone_index_column(entity)
        table = frame.table(entity)
        if column not in table.columns:
            problems.append(f"the {entity} table lacks {column!r}")
            continue
        if table[column].dtype != np.dtype("int64"):
            problems.append(f"{column!r} is {table[column].dtype}, not int64")
        if sorted(pd.unique(table[column]).tolist()) != list(range(clones)):
            problems.append(f"{column!r} does not take exactly the values 0 to K - 1")
    person = frame.table("person")
    own = person[ladder_clone_index_column("person")].to_numpy()
    for group in UK_NATIONAL_SCHEMA.group_entities:
        units = frame.table(group).set_index(UK_NATIONAL_SCHEMA.id_column(group))
        theirs = person[UK_NATIONAL_SCHEMA.membership_column(group)].map(
            units[ladder_clone_index_column(group)]
        )
        off = int((theirs.to_numpy() != own).sum())
        if off:
            problems.append(
                f"{off} person row(s) carry another index than their {group}"
            )
    return problems


def _copies_off_their_parents_clone(before: Frame, after: Frame, stage: str) -> int:
    """How many households new at ``stage`` carry another clone index than
    the household they copy. The parent is found by the copy's lineage
    columns, never by id arithmetic: ``spi_support_channel`` and
    ``spi_income_band_donors`` write its id in the copy's
    ``household_source_id``. At ``cgt_support_split`` the parent is the
    household whose support lineage the copy restates."""

    index = ladder_clone_index_column("household")
    parents = before.table("household")
    household = after.table("household")
    new = household.loc[~household["household_id"].isin(set(parents["household_id"]))]
    assert len(new), f"{stage} made no copy to check."
    if stage == CGT:
        keys = [
            support_source_id_column("household"),
            support_clone_index_column("household"),
        ]
        by_key = parents.set_index(keys)[index]
        assert by_key.index.is_unique, "The support lineage does not name one parent."
        found = by_key.reindex(pd.MultiIndex.from_frame(new[keys])).to_numpy()
    else:
        by_id = parents.set_index("household_id")[index]
        found = new[support_source_id_column("household")].map(by_id).to_numpy()
    return int((pd.isna(found) | (found != new[index].to_numpy())).sum())


def _copied(frame: Frame, clone: int) -> set[int]:
    """The households ``spi_support_channel`` copied in ``clone``, by the
    copies' source ids."""

    household = frame.table("household")
    rows = household[support_channel_column("household")].eq(
        SPI_SYNTHETIC_SUPPORT_CHANNEL
    ) & household[ladder_clone_index_column("household")].eq(clone)
    return set(household.loc[rows, support_source_id_column("household")].tolist())


def _seating(frame: Frame, clone: int) -> dict[int, float]:
    """``spi_income_band_donors``' seats in ``clone``: each donor's source
    household, and its band."""

    household = frame.table("household")
    donors = household.loc[
        household[HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR]
        & household[ladder_clone_index_column("household")].eq(clone)
    ]
    return dict(
        zip(
            donors[support_source_id_column("household")].tolist(),
            donors[SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN].tolist(),
            strict=True,
        )
    )


def _carriers(frame: Frame, clone: int) -> set[int]:
    """``spi_income_band_donors``' carriers in ``clone``, by the person each
    copy was made from."""

    person = frame.table("person")
    carriers = person.loc[
        person[PERSON_IS_SPI_INCOME_BAND_CARRIER]
        & person[ladder_clone_index_column("person")].eq(clone)
    ]
    return set(carriers[support_source_id_column("person")].tolist())


def _families(frame: Frame) -> pd.DataFrame:
    """``cgt_support_split``'s households, each with the root of its family:
    itself for a root or an undivided household, else the household it
    copies, found by its support lineage."""

    household = frame.table("household")
    keys = [
        support_source_id_column("household"),
        support_clone_index_column("household"),
    ]
    roots = household.loc[household[CGT_SUPPORT_COPY_INDEX_COLUMN].eq(0)]
    root_of = roots.set_index(keys)["household_id"]
    assert root_of.index.is_unique, "The support lineage does not name one root."
    root = root_of.reindex(pd.MultiIndex.from_frame(household[keys])).to_numpy()
    assert not pd.isna(root).any(), "A copy's support lineage names no root."
    return pd.DataFrame(
        {
            "household_id": household["household_id"].to_numpy(),
            "root": root,
            "source": household[SOURCE_HOUSEHOLD_ID_COLUMN].to_numpy(),
            "support": household[support_clone_index_column("household")].to_numpy(),
            "clone": household[ladder_clone_index_column("household")].to_numpy(),
            "copies": household[CGT_SUPPORT_COPIES_COLUMN].to_numpy(),
            "weight": np.asarray(frame.weights_for("household").values, dtype=float),
        }
    )


def _band_row(result, band: int) -> dict[str, object]:
    (row,) = [
        row for row in result.evidence()["bands"] if row["income_lower_bound"] == band
    ]
    return row


# --- the roster's post-clone stages -----------------------------------------------


def test_every_post_clone_stage_says_where_its_clone_zero_is_held() -> None:
    """The post-clone stages are the packaged roster's, read from
    source_stages.json (microcosm#931): every one is classified in
    :data:`_NESTING_HELD`, in the roster's order, uc_limited_capability and
    pip_points among them, so a stage the roster gains fails here until it is
    classified. Each class is what runs it: the stages this module runs are
    the ones its run lists name, and the prefix's are the roster's from
    geographic_expand through rfdr, as test_uk_clone_first_spine_prefix.py
    runs them."""

    assert tuple(_NESTING_HELD) == _POST_CLONE_STAGES
    assert {"uc_limited_capability", "pip_points"} <= set(_POST_CLONE_STAGES)
    classes: dict[str, list[str]] = {}
    for stage, held in _NESTING_HELD.items():
        classes.setdefault(held, []).append(stage)
    assert (
        tuple(classes[_IN_THE_PREFIX])
        == (_ROSTER[_ROSTER.index(G1) + 1 : _ROSTER.index("rfdr") + 1])
    )
    assert set(classes[_FRAME_HERE]) == set(_DRAW_STAGES) - {G1}
    assert set(classes[_COPIES_HERE]) == set(_WEIGHED_STAGES) - {G1}
    assert set(classes[_APPROXIMATELY_HERE]) == set(_STAGES) - set(_WEIGHED_STAGES)
    assert classes[_RECEIPT_HERE] == [HOUSEHOLD_DRAWS]
    assert classes[_FLAGS_AT_TWO_CLONES] == ["uc_housing_costs_claim"]
    assert classes[_SHARES_AT_TWO_CLONES] == ["uc_new_claimant_draw"]
    assert set(classes) == {
        _IN_THE_PREFIX,
        _FRAME_HERE,
        _COPIES_HERE,
        _APPROXIMATELY_HERE,
        _RECEIPT_HERE,
        _FLAGS_AT_TWO_CLONES,
        _SHARES_AT_TWO_CLONES,
        _AFTER_MERGE,
    }


# --- reported first ---------------------------------------------------------------


def test_stage_17_mass_scale_is_reported_first_and_is_one_at_every_k(runs) -> None:
    """Reported first: ``spi_income_band_donors``' mass scale at K = 1 and at
    each K.

    ``spi_income_band_donors`` funds each clone's donors at the scale that
    clone's own regions allow (microcosm#1815), so clone 0's weights and
    funding factors are K = 1's over K whatever the other clones hold; the
    receipt's scale is the least any clone takes. On this frame every
    clone's regions fund their donors in full, so every clone's scale, and
    the receipt's, is exactly one at K = 1 and at every K. The seats are
    counted on the eligible households in distinct sources, so the seating
    scale is exactly K = 1's.
    """

    report = _mass_scale_report(runs)
    one = runs[1].results[DONORS]
    assert one.mass_scale == 1.0, report
    for clones in _CLONE_COUNTS:
        many = runs[clones].results[DONORS]
        assert many.clone_count == clones
        assert many.mass_scale == one.mass_scale, report
        assert many.clone_mass_scales == (1.0,) * clones, report
        assert many.seating_scale == one.seating_scale, report
        assert many.evidence()["seating_scale"] == one.evidence()["seating_scale"]


# --- exact ------------------------------------------------------------------------


@pytest.mark.parametrize("clones", (1, *_CLONE_COUNTS))
def test_g1_is_the_clone_first_stand_in(runs, clones: int) -> None:
    """Bit for bit on every column the stand-in carries (the five id columns,
    the household clone index and source id, and the frame's own columns, text
    and booleans among them) and on the weights."""

    base = runs[1].frames[G1]
    expanded = runs[clones].frames[G1]
    stand_in = clone_first_frame(_base_frame(), clones)
    for entity in stand_in.entities:
        table = stand_in.table(entity)
        pd.testing.assert_frame_equal(
            expanded.table(entity)[list(table.columns)], table, check_exact=True
        )
    got, want = expanded.weights_for("household"), stand_in.weights_for("household")
    assert got.kind is want.kind is WeightKind.DESIGN
    assert got.values.tobytes() == want.values.tobytes()
    assert len(expanded.table("household")) == clones * len(base.table("household"))


@pytest.mark.parametrize("clones", _CLONE_COUNTS)
def test_clone_zero_is_the_one_clone_frame_with_its_ids_and_g1_columns(
    runs, clones: int
) -> None:
    one, many = runs[1].frames[G1], runs[clones].frames[G1]
    written = set(UK_GEOGRAPHIC_EXPAND_OUTPUT_COLUMNS)
    for entity in UK_NATIONAL_SCHEMA.entities:
        table = many.table(entity)
        clone_zero = table.loc[table[ladder_clone_index_column(entity)].eq(0)]
        # Clone-major: clone 0 is the frame's first rows, every column and
        # dtype as at one clone, the ids and the source columns among them.
        assert clone_zero.index.tolist() == list(range(len(one.table(entity))))
        pd.testing.assert_frame_equal(clone_zero, one.table(entity), check_exact=True)
        written -= set(table.columns)
    assert not written, "Some of G1's columns were not compared."


@pytest.mark.parametrize("clones", (1, *_CLONE_COUNTS))
def test_every_frame_carries_k_clone_indices_and_every_copy_its_parents(
    runs, clones: int
) -> None:
    run = runs[clones]
    for stage in _STAGES:
        problems = _clone_index_problems(run.frames[stage], clones)
        assert not problems, f"After {stage} at K={clones}: {problems}."
    for before, stage in pairwise(_STAGES):
        off = _copies_off_their_parents_clone(
            run.frames[before], run.frames[stage], stage
        )
        assert off == 0, (
            f"{off} household(s) {stage} made at K={clones} carry another clone "
            "index than the household they copy."
        )


@pytest.mark.parametrize("clones", _CLONE_COUNTS)
def test_stage_16_copies_the_one_clone_households_in_clone_zero(
    runs, clones: int
) -> None:
    """The share divides by the distinct sources, so its probability is K = 1's,
    and each household is drawn on a uniform keyed on its own id, which clone 0
    shares with K = 1. So clone 0 copies exactly K = 1's households, the copies'
    ids included, and the other clones draw on their own ids."""

    one, many = runs[1], runs[clones]
    reference = _copied(one.frames[SPI], 0)
    assert reference
    assert _copied(many.frames[SPI], 0) == reference
    copies_once = {
        household_id
        for household_id in _clone_zero_ids(one.frames[SPI])
        if household_id not in _clone_zero_ids(one.frames[G1])
    }
    assert {
        household_id
        for household_id in _clone_zero_ids(many.frames[SPI])
        if household_id not in _clone_zero_ids(many.frames[G1])
    } == copies_once
    for field in (
        "expected_spi_households",
        "spi_source_households",
        "spi_inclusion_probability",
    ):
        assert getattr(many.results[SPI], field) == getattr(one.results[SPI], field)
    assert any(
        _copied(many.frames[SPI], clone) != reference for clone in range(1, clones)
    )


@pytest.mark.parametrize("clones", _CLONE_COUNTS)
def test_stage_17_seats_the_one_clone_households_in_clone_zero(
    runs, clones: int
) -> None:
    """Clone 0 walks exactly K = 1's candidates on the same keyed uniforms with
    the same seats, so it seats K = 1's households in K = 1's bands, with K =
    1's carriers. Every clone seats the same number in each band."""

    one, many = runs[1].frames[DONORS], runs[clones].frames[DONORS]
    report = _mass_scale_report(runs)
    seating = _seating(one, 0)
    assert seating, report
    assert _seating(many, 0) == seating, report
    assert _carriers(many, 0) == _carriers(one, 0), report
    seats = Counter(seating.values())
    for clone in range(clones):
        assert Counter(_seating(many, clone).values()) == seats, report
    rows_once = {row["lower_bound"]: row for row in runs[1].results[DONORS].band_rows}
    for row in runs[clones].results[DONORS].band_rows:
        once = rows_once[row["lower_bound"]]
        assert row["donor_households"] == clones * once["donor_households"]
        assert row["carriers"] == clones * once["carriers"]


# --- tolerances ---------------------------------------------------------------------


def test_the_corrections_reach_rows_the_weight_classes_compare(runs) -> None:
    """The premise that keeps the corrected rows' class from passing empty: on
    this frame ``spi_support_channel``'s and ``spi_income_band_donors``'
    exact-total corrections each move a row of the one-clone frame, which
    every K's clone 0 is held to. A change to either stage's arithmetic can
    move the corrections elsewhere; then pick another :data:`_WEIGHT_SEED` at
    which this holds."""

    one = runs[1]
    for stage in (SPI, DONORS):
        assert one.moved[stage] & _clone_zero_ids(one.frames[stage]), stage
    # And spi_income_band_donors holds incumbents of a stratum
    # spi_support_channel's correction reached that no correction moved, so
    # their class is exercised too.
    for clones in _CLONE_COUNTS:
        assert _in_a_reached_stratum(one, runs[clones], DONORS), clones


@pytest.mark.parametrize("stage", _WEIGHED_STAGES)
@pytest.mark.parametrize("clones", _CLONE_COUNTS)
def test_k_times_clone_zero_weights_nest_on_the_one_clone_weights(
    runs, clones: int, stage: str
) -> None:
    """K x each clone-0 weight against K = 1's, held exactly (as fractions):

    - **Rows an exact-total correction moved** (:func:`_reached`): within
      ``rows x K x 2.2e-16`` relative. ``rows`` is the one-clone frame's
      household count at the stage. On a row of average weight the bound is
      about K ulps of the total: a correction moves its row by about an ulp of
      the total, and K x a clone-0 weight scales that by K.
    - **``spi_income_band_donors``' other incumbents of a stratum a
      correction reached** (:func:`_in_a_reached_stratum`): within the
      stage's :data:`_STEP_ULPS` ulps at every K, K = 2 included.
    - **Every other row at K = 2**: bitwise, since halving is exact.
    - **Every other row at K = 3, 7 and 15**: within one ulp where the 1/K split
      alone rounds (:func:`_split_only`), and within :data:`_STEP_ULPS` ulps
      elsewhere.
    """

    one, many = runs[1], runs[clones]
    reference = _weights(one.frames[stage])
    clone_zero = _clone_zero_ids(many.frames[stage])
    assert clone_zero == set(reference.index), (
        f"Clone 0 at K={clones} after {stage} is not the one-clone frame's households."
    )
    scaled = _weights(many.frames[stage]).loc[reference.index]
    rows = len(reference)
    reached = _reached(one, many, stage)
    in_a_reached_stratum = _in_a_reached_stratum(one, many, stage)
    split_only = _split_only(one, stage)
    power_of_two = clones & (clones - 1) == 0
    corrected_bound = Fraction(rows * clones) * Fraction(_EPSILON)
    classes: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    for household_id, weight, expected in zip(
        reference.index.tolist(), scaled.tolist(), reference.tolist(), strict=True
    ):
        difference = abs(Fraction(weight) * clones - Fraction(expected))
        if household_id in reached:
            classes["corrected"] += 1
            if difference > corrected_bound * Fraction(expected):
                failures["corrected rows beyond rows x K x 2.2e-16 relative"] += 1
        elif household_id in in_a_reached_stratum:
            limit = _STEP_ULPS[stage]
            classes["in a corrected stratum"] += 1
            if difference > limit * Fraction(float(np.spacing(expected))):
                failures[f"rows in a corrected stratum beyond {limit} ulp(s)"] += 1
        elif power_of_two:
            classes["bitwise"] += 1
            if difference:
                failures["uncorrected rows not bitwise at a power-of-two K"] += 1
        else:
            limit = 1 if household_id in split_only else _STEP_ULPS[stage]
            classes[f"within {limit} ulp(s)"] += 1
            if difference > limit * Fraction(float(np.spacing(expected))):
                failures[f"uncorrected rows beyond {limit} ulp(s)"] += 1
    assert not failures, (
        f"After {stage} at K={clones}, of {rows} clone-0 rows "
        f"({dict(classes)}): {dict(failures)}. {_mass_scale_report(runs)}."
    )
    uncorrected = sum(
        count
        for name, count in classes.items()
        if name not in ("corrected", "in a corrected stratum")
    )
    assert uncorrected, f"No uncorrected row was compared after {stage}."


# --- cgt_support_split, approximately ---------------------------------------------


@pytest.mark.parametrize("clones", _CLONE_COUNTS)
def test_stage_42_nests_only_approximately(runs, clones: int) -> None:
    """``cgt_support_split`` nests only approximately; these are the checks
    that hold.

    - **Roots.** Every row ``spi_income_band_donors`` wrote stays a root, so
      clone 0's roots are K = 1's.
    - **Family mass.** Each household's family (root and copies) keeps its
      mass. So K x a clone-0 family's mass is K = 1's within the corrected
      rows' class, wherever the walk stopped and however the family was
      divided.
    - **The divided band.** Band 0's whole pool is divided at every K, so the
      selection nests there. Each clone-0 household in it is divided as at
      K = 1, except where the K-ulp snap applies: a one-clone quotient within
      K ulps (and the weights' tolerance) of an integer can count one copy
      fewer.
    - **The crossed band.** Band 37,700's walk stops past its support mass by
      less than the row that crosses it, at K as at one clone. So the selected
      masses differ by less than the heavier crossing row, not by the same
      households. The walk can stop inside a household's clones, and since
      ties are keyed per row, clone 0 need not be among the clones taken. The
      messages say whether either happened.
    - **Rule B.** The exact-total correction moves at most one row, within the
      corrected rows' class of its uncorrected weight; it can be a copy (the
      last test). Every other root and copy of a divided household weighs
      bitwise w / n.
    """

    one, many = runs[1], runs[clones]
    rows = len(one.frames[CGT].table("household"))
    tolerance = rows * clones * _EPSILON
    families = {k: _families(run.frames[CGT]) for k, run in ((1, one), (clones, many))}

    # Every selected household here is divided (K x its weight exceeds 60),
    # so a household is selected exactly where it has more than one copy.
    for k, run in ((1, one), (clones, many)):
        roots = families[k].loc[families[k]["household_id"] == families[k]["root"]]
        assert run.results[CGT].households_selected == int((roots["copies"] > 1).sum())

    # Roots and family mass.
    masses = {
        k: {
            root: math.fsum(group.tolist())
            for root, group in family.groupby("root")["weight"]
        }
        for k, family in families.items()
    }
    many_roots = families[clones].loc[
        (families[clones]["household_id"] == families[clones]["root"])
        & families[clones]["clone"].eq(0),
        "household_id",
    ]
    assert set(many_roots.tolist()) == set(masses[1])
    off = sum(
        1
        for root, mass in masses[1].items()
        if abs(clones * masses[clones][root] - mass) > tolerance * mass
    )
    assert off == 0, f"{off} clone-0 family mass(es) at K={clones} do not nest."

    # The divided band: whole pool at every K, copy counts as at one clone.
    weights_17 = {
        k: _weights(run.frames[DONORS]) for k, run in ((1, one), (clones, many))
    }
    roots_once = families[1].loc[families[1]["household_id"] == families[1]["root"]]
    bands = cgt_support_income_band(
        one.frames[DONORS].table("person"),
        household_ids=roots_once["household_id"].to_numpy(),
        parameters=PARAMETERS,
    )
    for result in (one.results[CGT], many.results[CGT]):
        row = _band_row(result, _EXHAUSTED_BAND)
        assert row["pool_exhausted"]
        assert row["households_selected"] == row["pool_households"] > 0
    copies = {
        k: family.set_index("household_id")["copies"] for k, family in families.items()
    }
    snapped = miscounted = 0
    for household_id in roots_once.loc[bands == _EXHAUSTED_BAND, "household_id"]:
        quotient = weights_17[1][household_id] / CGT_SUPPORT_MAXIMUM_COPY_WEIGHT
        nearest = round(quotient)
        window = clones * float(np.spacing(float(nearest))) + tolerance * quotient
        counted = int(copies[clones][household_id]) - int(copies[1][household_id])
        if abs(quotient - nearest) <= window:
            snapped += 1
            miscounted += abs(counted) > 1
        else:
            miscounted += counted != 0
    assert miscounted == 0, (
        f"{miscounted} clone-0 household(s) of the divided band at K={clones} "
        f"are divided otherwise than at K=1 ({snapped} in the snap window)."
    )

    # The crossed band: the same mass within the heavier crossing row. Its
    # households at K are grouped by what their clones share, the survey
    # household and the support copy, to say where the walk stopped.
    crossed = {
        k: _band_row(run.results[CGT], _CROSSING_BAND)
        for k, run in ((1, one), (clones, many))
    }
    roots = families[clones].loc[
        families[clones]["household_id"] == families[clones]["root"]
    ]
    in_band = cgt_support_income_band(
        many.frames[DONORS].table("person"),
        household_ids=roots["household_id"].to_numpy(),
        parameters=PARAMETERS,
    )
    taken = roots.loc[in_band == _CROSSING_BAND].assign(
        taken=lambda table: table["copies"] > 1
    )
    by_household = taken.groupby(["source", "support"])["taken"]
    partial = by_household.any() & ~by_household.all()
    clone_zero = taken.loc[taken["clone"].eq(0)].set_index(["source", "support"])
    left = partial & clone_zero["taken"].reindex(partial.index).eq(False)
    walk = (
        f"at K={clones} the walk stopped inside {int(partial.sum())} household(s)' "
        f"clones, {int(left.sum())} of them leaving clone 0"
    )
    for row in crossed.values():
        assert not row["pool_exhausted"], walk
        assert row["selected_mass"] >= row["support_mass"], walk
    assert abs(crossed[clones]["selected_mass"] - crossed[1]["selected_mass"]) < max(
        crossed[1]["heaviest_selected_weight"],
        crossed[clones]["heaviest_selected_weight"],
    ), walk

    # Rule B: at most one row moved, within the corrected class; every other
    # root and copy of a divided household at bitwise w / n.
    for k, run in ((1, one), (clones, many)):
        moved = run.moved[CGT]
        assert len(moved) <= 1, f"{len(moved)} rows took the correction at K={k}."
        weights = _weights(run.frames[CGT])
        for household_id in moved:
            before = run.uncorrected[CGT][household_id]
            assert abs(weights[household_id] - before) <= (
                rows * k * _EPSILON * before
            ), f"Rule B's row at K={k} moved beyond the corrected rows' class."
        family = families[k]
        divided = family.loc[family["copies"] > 1]
        expected = (
            weights_17[k].reindex(divided["root"]).to_numpy()
            / divided["copies"].to_numpy()
        )
        off_rule = set(
            divided.loc[divided["weight"].to_numpy() != expected, "household_id"]
        )
        assert off_rule <= moved, (
            f"{len(off_rule - moved)} row(s) of divided households at K={k} are off "
            "w / n without taking the correction."
        )


# --- rule B on a copy, through G1 ---------------------------------------------------
#
# test_uk_cgt_support.py's nesting scenario (test_support's NESTING_* data):
# nine one-person households. Band 0 holds exact multiples of 60, a weight one
# ulp below 300, a light one and a non-multiple, and asks for far more than its
# pool, so the whole pool is divided at every clone count. Band 37,700 asks for
# nothing, so its household (9,000) and the light one are the households the
# split leaves whole. At 7 and 13 clones none of their clones can carry the
# correction, so spi_support's shared fallback puts it on the last row: the
# last copy of the 7,620 household's last clone (127 rows, copy index 126).


@pytest.mark.parametrize("clones", (1, 2, 3, 7, 11, 13, 15))
def test_rule_b_puts_the_correction_on_a_copy_at_seven_and_thirteen_clones(
    monkeypatch, clones: int
) -> None:
    base = support_frame(
        weights=NESTING_WEIGHTS, wealth=NESTING_WEALTH, incomes=NESTING_INCOMES
    )
    handed: list[np.ndarray] = []
    monkeypatch.setattr(
        cgt_support,
        "_exact_support_weights",
        _recording(cgt_support._exact_support_weights, handed),
    )
    expanded = expand_uk_geographic_clones(base, clones=clones).frame
    split = _cgt_transform(NESTING_TOP_CELLS)(expanded)
    stand_in = _cgt_transform(NESTING_TOP_CELLS)(clone_first_frame(base, clones))
    assert len(handed) == 2
    values = handed[0]
    weights = np.asarray(split.weights_for("household").values, dtype=float)

    # G1 is a drop-in for the stand-in here: the split weighs its output's rows
    # bit for bit as it weighs the stand-in's, and keeps the total exactly.
    assert (
        weights.tobytes()
        == np.asarray(stand_in.weights_for("household").values).tobytes()
    )
    assert (
        split.weights_for("household").total == expanded.weights_for("household").total
    )
    moved = np.flatnonzero(weights != values).tolist()
    if clones not in (7, 13):
        assert moved == []
        return
    assert moved == [len(weights) - 1]
    last = split.table("household").iloc[-1]
    assert bool(last[HOUSEHOLD_IS_CGT_SUPPORT_COPY])
    assert int(last[SOURCE_HOUSEHOLD_ID_COLUMN]) == 4
    assert int(last[ladder_clone_index_column("household")]) == clones - 1
    assert int(last[CGT_SUPPORT_COPY_INDEX_COLUMN]) == 126
    # About an ulp of the total off w / n: below 1e-12 of the copy's weight.
    assert abs(weights[-1] - values[-1]) < 1e-12 * values[-1]


# --- frs_take_up and frs_person_draws, through G1 -------------------------------------
#
# Both run after G1, on every clone (microcosm#931). frs_take_up's Child
# Benefit, Pension Credit and Universal Credit flags fill an anchored
# residual, int(rate x units) less the anchors, and frs_person_draws walks
# its apprentices to the rate times the weight aged 21 to 24, each within its
# own clone; every other draw of the two is keyed on the row's own id.
# Invented households: a family unit whose adult is 25 to 64, in work in two
# households of three; a child in every third, some with reported Child
# Benefit; in every other, a unit of one person of an apprentice's age, in
# turn an employee aged 21 and a self-employed person aged 23; a pensioner's
# unit in every fourth, some with reported Pension Credit; and reported
# Universal Credit on every fifth family adult.

#: The stages the invented frame goes through, in spine order.
_DRAW_STAGES = _in_roster_order(G1, TAKE_UP, PERSON_DRAWS)
_TAKE_UP_HOUSEHOLDS = 60
#: Invented design weights' seed (:func:`_design_weights`).
_TAKE_UP_WEIGHT_SEED = 11
#: The three anchored draws' rate and the apprentices' rate per head. At
#: these, each of the four draws counted once over every clone moves clone 0
#: at some K (asserted), so the count within each clone is what nests them.
_ANCHORED_RATE = 0.55
_APPRENTICE_RATE = 0.4
#: frs_take_up's anchored draws: each flag, its contract rate and its anchor.
_ANCHORED_DRAWS = {
    "would_claim_child_benefit": ("child_benefit", "child_benefit_reported_anchor"),
    "would_claim_pc": ("pension_credit", "pension_credit_reported_anchor"),
    "would_claim_uc": ("universal_credit", "universal_credit_reported_anchor"),
}
#: How far, relative to its target, the one-clone apprentice walk must stop
#: from a near-tie for its clone-0 flags to be exact at any K: far above the
#: rounding of weights split by K and summed over a frame of this size.
_WALK_MARGIN = 1e-9


class _NestingRatesContract(_Contract):
    """test_support's take-up contract at the section's anchored and
    apprentice rates."""

    rates = {
        **_Contract.rates,
        **{key: _ANCHORED_RATE for key, _ in _ANCHORED_DRAWS.values()},
        "apprentice_stock_19_to_24": _APPRENTICE_RATE,
    }


def _take_up_frame() -> Frame:
    people: list[dict[str, object]] = []
    units: list[dict[str, object]] = []
    households: list[dict[str, object]] = []
    for sernum in range(1, _TAKE_UP_HOUSEHOLDS + 1):
        households.append(
            {"household_id": sernum, "region": "LONDON" if sernum % 2 else "SCOTLAND"}
        )
        # (unit, age, employment status, UC claimant or partner, and the
        # Child Benefit, Pension Credit and Universal Credit reported)
        members = [
            (
                1,
                25 + (sernum * 7) % 40,
                "FT_EMPLOYED" if sernum % 3 else "UNEMPLOYED",
                True,
                0,
                0,
                30 * (sernum % 5 == 0),
            )
        ]
        if sernum % 3 == 0:
            members.append(
                (1, sernum % 12, "CHILD", False, 20 * (sernum % 2 == 0), 0, 0)
            )
        if sernum % 2 == 0:
            employee = sernum % 4 == 0
            members.append(
                (
                    2,
                    21 if employee else 23,
                    "FT_EMPLOYED" if employee else "FT_SELF_EMPLOYED",
                    True,
                    0,
                    0,
                    0,
                )
            )
        if sernum % 4 == 1:
            members.append(
                (3, 68 + sernum % 9, "RETIRED", True, 0, 15 * (sernum % 8 == 1), 0)
            )
        units.extend(
            {
                "benunit_id": sernum * 100 + unit,
                "is_married": unit == 1 and sernum % 6 == 0,
            }
            for unit in sorted({member[0] for member in members})
        )
        for position, (unit, age, status, claimant, cb, pc, uc) in enumerate(
            members, start=1
        ):
            people.append(
                {
                    "person_id": sernum * 1000 + position,
                    "person_benunit_id": sernum * 100 + unit,
                    "person_household_id": sernum,
                    "age": age,
                    "employment_status": status,
                    "is_in_full_time_education": False,
                    "months_since_last_birthday": 6.0,
                    "is_uc_claimant": claimant,
                    "child_benefit_reported": cb,
                    "pension_credit_reported": pc,
                    "universal_credit_reported": uc,
                }
            )
    return uk_national_frame(
        person=pd.DataFrame(people),
        benunit=pd.DataFrame(units),
        household=pd.DataFrame(households),
        household_weights=_design_weights(
            _TAKE_UP_WEIGHT_SEED, 150.0, 1_500.0, _TAKE_UP_HOUSEHOLDS
        ),
        time_period=_PERIOD,
        weight_kind=WeightKind.DESIGN,
    )


@pytest.fixture(scope="module")
def draw_runs() -> dict[int, dict[str, Frame]]:
    """The invented frame through G1, frs_take_up and frs_person_draws at
    K = 1 and at every K of :data:`_CLONE_COUNTS`: each stage's frame."""

    contract = _NestingRatesContract()
    base = _take_up_frame()
    runs: dict[int, dict[str, Frame]] = {}
    with pytest.MonkeyPatch.context() as patch:
        # The apprentices' relief reads an installed engine; their draw does not.
        patch.setattr(frs_person_draws, "_installed_uk_system", lambda: None)
        for clones in (1, *_CLONE_COUNTS):
            transforms = (
                UKGeographicExpandStageTransform(_packaged_stage(G1), clones=clones),
                UKFRSTakeUpStageTransform(
                    contract=contract,
                    stage=_packaged_stage(TAKE_UP),
                    population_policy=_POLICY,
                ),
                UKFRSPersonDrawsStageTransform(
                    contract=contract, stage=_packaged_stage(PERSON_DRAWS)
                ),
            )
            frame = base
            runs[clones] = {}
            for stage, transform in zip(_DRAW_STAGES, transforms, strict=True):
                frame = transform(frame)
                runs[clones][stage] = frame
    return runs


def _differing_columns(one: Frame, many: Frame) -> list[str]:
    """The columns on which clone 0 of ``many`` is not ``one``: every table's,
    by name, after its rows and column order are checked."""

    differing = []
    for entity in UK_NATIONAL_SCHEMA.entities:
        reference = one.table(entity)
        table = many.table(entity)
        clone_zero = table.loc[table[ladder_clone_index_column(entity)].eq(0)]
        assert clone_zero.index.tolist() == list(range(len(reference))), entity
        assert list(clone_zero.columns) == list(reference.columns), entity
        differing += [
            f"{entity}.{column}"
            for column in reference.columns
            if not clone_zero[column].equals(reference[column])
        ]
    return differing


def _apprentice_ages_and_employees(
    person: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """The people aged 21 to 24, and the employees among them the walk can
    flag: those outside full-time education."""

    age = person["age"].to_numpy()
    in_ages = (age >= APPRENTICE_MIN_AGE) & (age < APPRENTICE_MAX_AGE_EXCLUSIVE)
    eligible = (
        in_ages
        & person["employment_status"].isin(APPRENTICE_EMPLOYEE_STATUSES).to_numpy()
        & ~person[APPRENTICE_EXCLUDED_FLAG].to_numpy(dtype=bool)
    )
    return in_ages, eligible


def _apprentice_walk_margin(frame: Frame) -> float:
    """How far, relative to its target, the apprentice walk on ``frame`` (one
    clone) stops from a near-tie: from every point where it would stop at
    another prefix, the midpoints between consecutive prefixes' weights in
    draw order (no one flagged among them), and from the eligible weight,
    past which it flags everyone."""

    person = frame.table("person")
    weights = uk_person_household_weights(frame)
    in_ages, eligible = _apprentice_ages_and_employees(person)
    target = _APPRENTICE_RATE * float(weights[in_ages].sum())
    uniforms = frs_person_draws._draws(
        person["person_id"].to_numpy(), APPRENTICE_OUTPUT
    )
    order = np.argsort(uniforms[eligible], kind="stable")
    prefixes = np.concatenate(([0.0], np.cumsum(weights[eligible][order])))
    stops = np.concatenate(((prefixes[:-1] + prefixes[1:]) / 2, prefixes[-1:]))
    return float(np.min(np.abs(stops - target)) / target)


@pytest.mark.parametrize("stage", (TAKE_UP, PERSON_DRAWS))
@pytest.mark.parametrize("clones", _CLONE_COUNTS)
def test_clone_zero_takes_the_one_clone_draws_of_the_take_up_stages(
    draw_runs, clones: int, stage: str
) -> None:
    """Clone 0 of frs_take_up's and of frs_person_draws' output is the
    one-clone frame, every column and dtype, at every K:

    - **The anchored residual.** Each clone counts ``int(rate x units)`` and
      its anchors over its own benefit units, which clone 0 shares with one
      clone, ids, anchors and population included.
    - **The apprentice walk.** Each clone walks its own employees to the rate
      times its own weight aged 21 to 24. Clone 0's weights are one clone's
      over K, so its walk compares one clone's prefixes over K: exactly at
      K = 2, and here at every K, since the one-clone walk stops
      :data:`_WALK_MARGIN` or more from a near-tie (asserted).
    - **Every other draw** is keyed on the row's own id.
    """

    one, many = draw_runs[1][stage], draw_runs[clones][stage]
    if stage == PERSON_DRAWS:
        margin = _apprentice_walk_margin(draw_runs[1][TAKE_UP])
        assert margin >= _WALK_MARGIN, "The one-clone apprentice walk is near a tie."
        person = one.table("person")
        _, employees = _apprentice_ages_and_employees(person)
        flagged = int(person[APPRENTICE_OUTPUT].sum())
        assert 0 < flagged < int(employees.sum()), (
            "The walk flags no one or every employee."
        )
    differing = _differing_columns(one, many)
    assert not differing, f"Clone 0 after {stage} at K={clones} differs on {differing}."


def test_the_draws_counted_over_every_clone_would_move_clone_zero(draw_runs) -> None:
    """Not vacuous: frs_take_up's three anchored draws counted once over every
    clone's units, the way the stage counted before it took the count within
    each clone, and the apprentice walk over every clone's employees at once,
    each move clone 0 off the one-clone flags at some K. So the count within
    each clone is what nests them."""

    contract = _NestingRatesContract()
    one = draw_runs[1][PERSON_DRAWS]
    reference = {
        "benunit": one.table("benunit").set_index("benunit_id"),
        "person": one.table("person").set_index("person_id"),
    }
    moved: Counter[str] = Counter()
    for clones in _CLONE_COUNTS:
        expanded = draw_runs[clones][G1]
        person, benunit = expanded.table("person"), expanded.table("benunit")
        anchors = aggregate_person_reported_to_benunit(person, benunit)
        population = uc_age_eligible_benunits(person, benunit, _POLICY)
        ids = benunit["benunit_id"].to_numpy()
        for flag, (key, anchor) in _ANCHORED_DRAWS.items():
            pooled = assign_binary_with_anchored_residual(
                frs_take_up._draws(ids, flag),
                contract.rate(key),
                anchors[anchor].to_numpy(dtype=bool),
                population=population if flag == "would_claim_uc" else None,
            )
            expected = reference["benunit"][flag]
            pooled = pd.Series(pooled, index=ids).loc[expected.index]
            moved[flag] += not pooled.equals(expected.astype(bool))
        drawn = draw_runs[clones][TAKE_UP]
        walk = derive_is_apprentice(
            drawn.table("person"),
            rate=_APPRENTICE_RATE,
            person_weights=uk_person_household_weights(drawn),
            person_sources=own_source_households(drawn.table("person")),
        )
        expected = reference["person"][APPRENTICE_OUTPUT]
        pooled = pd.Series(walk.flags, index=drawn.table("person")["person_id"])
        moved[APPRENTICE_OUTPUT] += not pooled.loc[expected.index].equals(expected)
    assert set(moved) == {*_ANCHORED_DRAWS, APPRENTICE_OUTPUT}
    assert all(moved.values()), (
        f"Draws whose pooled count never moves clone 0: {moved}."
    )


# --- the draws behind the clones ----------------------------------------------------
#
# frs_take_up, frs_person_draws and frs_household_draws run on every clone,
# after G1, and count their receipts' support before the copies, in true
# source households (microcosm#931). Invented households: four families, each
# with a claimant in work, a child under two and a child of three in their
# unit, and an employee of an apprentice's age in a unit of their own; and
# four pensioners living alone. Half are in Scotland.

_DRAW_FAMILIES = 4
_DRAW_PENSIONERS = 4
#: Receipt fields measured over every clone: the flags' shares, which each
#: clone's own draws move, and their targets, of which the weighted means
#: (the Scottish Child Payment's and Universal Credit childcare's) are K = 1's
#: only to rounding. How many values a flag takes is counted in clone 0's
#: rows, so it is compared.
_DRAW_SHARE_FIELDS = frozenset({"target", "weighted_share"})
#: The apprentice receipt's fields that do not move with K: its supports,
#: counted in clone 0's people in true source households, and whether the
#: draw was cap-bound, which compares sums over every clone that are one
#: clone's to rounding. Its masses are sums over every clone.
_APPRENTICE_COUNT_FIELDS = (
    "population_support",
    "eligible_support",
    "flagged_support",
    "cap_bound",
)


class _CertainHoursContract(_Contract):
    """test_support's take-up contract with the extended hours certain, and
    an apprentice rate at which the walk flags some of the four employees.

    The under-two usage flag's population is the children under two in units
    drawn to claim the extended hours. Each clone draws its own claimants, on
    its own ids, so below a rate of one that population, and its support,
    grows with K; at one it is every such child on every clone."""

    rates = {
        **_Contract.rates,
        "extended_childcare": 1.0,
        "apprentice_stock_19_to_24": 0.7,
    }


def _draws_frame() -> Frame:
    people: list[dict[str, object]] = []
    units: list[dict[str, object]] = []
    households: list[dict[str, object]] = []
    for sernum in range(1, _DRAW_FAMILIES + _DRAW_PENSIONERS + 1):
        households.append(
            {
                "household_id": sernum,
                "region": "SCOTLAND" if sernum % 2 else "LONDON",
                "household_weight": 300.0 + 40.0 * sernum,
            }
        )
        # (unit, age, employment status, UC claimant or partner)
        if sernum <= _DRAW_FAMILIES:
            members = (
                (1, 38, "FT_EMPLOYED", True),
                (1, 1, "CHILD", False),
                (1, 3, "CHILD", False),
                (2, 22, "FT_EMPLOYED", True),
            )
        else:
            members = ((1, 70, "RETIRED", True),)
        units.extend(
            {"benunit_id": sernum * 100 + unit, "is_married": False}
            for unit in sorted({member[0] for member in members})
        )
        for position, (unit, age, status, claimant) in enumerate(members, start=1):
            people.append(
                {
                    "person_id": sernum * 1000 + position,
                    "person_benunit_id": sernum * 100 + unit,
                    "person_household_id": sernum,
                    "age": age,
                    "employment_status": status,
                    "is_in_full_time_education": False,
                    "months_since_last_birthday": 6.0,
                    "is_uc_claimant": claimant,
                    "child_benefit_reported": 0,
                    "pension_credit_reported": 0,
                    "universal_credit_reported": 0,
                }
            )
    return uk_national_frame(
        person=pd.DataFrame(people),
        benunit=pd.DataFrame(units),
        household=pd.DataFrame(households),
        time_period=_PERIOD,
    )


def _draw_counts(frame: Frame) -> dict[str, dict[str, object]]:
    """frs_take_up and frs_person_draws on ``frame``, in spine order, under
    their packaged declarations, then the take-up signal receipt
    property_purchases records on the two purchase flags it draws
    (microcosm#1521), here on flags drawn at one half on each household's own
    id. The fields of the receipts that do not move with K: each take-up
    flag's population support
    and distinct values, with its nesting count or why it is unmeasured, and
    the apprentice draw's supports and whether it was cap-bound. The flags'
    shares, their targets and the apprentices' masses are left out: each
    clone draws its own flags, and a target or mass summed over every clone
    is K = 1's only to rounding."""

    contract = _CertainHoursContract()
    transforms = (
        UKFRSTakeUpStageTransform(
            contract=contract,
            stage=_packaged_stage("frs_take_up"),
            population_policy=_POLICY,
        ),
        UKFRSPersonDrawsStageTransform(
            contract=contract, stage=_packaged_stage("frs_person_draws")
        ),
    )
    counts: dict[str, dict[str, object]] = {}
    evidences = []
    for transform in transforms:
        frame = transform(frame)
        evidences.append(transform.checkpoint_metadata()["evidence"])
    ids = frame.table("household")["household_id"].to_numpy()
    frame = frame.with_columns(
        "household",
        **{
            flag: stable_identity_uniforms(ids, seed=0, salt=flag) < 0.5
            for flag in MAIN_RESIDENCE_FLAG_COLUMNS
        },
        **{rate: 0.5 for rate in MAIN_RESIDENCE_RATE_COLUMNS},
    )
    evidences.append(
        {
            "stage": "property_purchases",
            "take_up_signal": uk_take_up_signal_receipt(
                frame,
                outputs=take_up_signal_outputs(PROPERTY_PURCHASES_OUTPUT_COLUMNS),
                contract=None,
            ),
        }
    )
    for evidence in evidences:
        counts[evidence["stage"]] = {
            "flags": [
                {
                    key: value
                    for key, value in row.items()
                    if key not in _DRAW_SHARE_FIELDS
                }
                for row in evidence["take_up_signal"]["flags"]
            ]
        }
        if "apprentice_receipt" in evidence:
            receipt = evidence["apprentice_receipt"]
            counts[evidence["stage"]]["apprentices"] = {
                key: receipt[key] for key in _APPRENTICE_COUNT_FIELDS
            }
    return counts


def test_the_draws_count_in_source_households_on_every_clone(monkeypatch) -> None:
    # The apprentices' relief reads an installed engine; their counts do not.
    monkeypatch.setattr(frs_person_draws, "_installed_uk_system", lambda: None)
    base = _draws_frame()
    one = _draw_counts(clone_first_frame(base, 1))
    three = clone_first_frame(base, 3)
    assert _draw_counts(three) == one

    # Not vacuous: every household flag rests on the eight households, which
    # reads "3-9", and so do the apprentices, three of whose four employees
    # the walk flags, while three clones' rows would read another band.
    households = len(base.table("household"))
    assert {
        row["population_support"] for row in one["property_purchases"]["flags"]
    } == {UK_BELOW_TEN_BAND}
    assert one["frs_person_draws"]["apprentices"] == {
        "population_support": UK_BELOW_TEN_BAND,
        "eligible_support": UK_BELOW_TEN_BAND,
        "flagged_support": UK_BELOW_TEN_BAND,
        "cap_bound": False,
    }
    assert support_band(3 * households) != UK_BELOW_TEN_BAND
    # Without the lineage, as a node not given it would read the frame, the
    # draws count each clone as a household of its own.
    lineage = [SOURCE_HOUSEHOLD_ID_COLUMN, ladder_clone_index_column("household")]
    rows = Frame(
        {
            entity: (
                three.table(entity).drop(columns=lineage)
                if entity == "household"
                else three.table(entity)
            )
            for entity in three.entities
        },
        three.schema,
        {"household": three.weights_for("household")},
        three.strata,
        metadata=three.metadata,
    )
    assert {
        row["population_support"]
        for row in _draw_counts(rows)["property_purchases"]["flags"]
    } == {support_band(3 * households)}
