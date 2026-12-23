"""UK SPI income band donors: reserved support rows for the top of the distribution.

The synthetic SPI channel (``spi_support_channel``) copies FRS households at
zero weight and lets the income stage draw their leaves from a quantile forest
conditioned on age, gender and region. A draw lands above GBP 2m with the
population probability, so ten thousand synthetic households carry an
expected two such people and the built spine carries none; HMRC's Table 2.5
puts ten thousand taxpayers and over twenty billion pounds of liabilities
there. This stage reserves rows for every Table 2.5 band from GBP 200,000 the
way the retired ``cgt_band_donors`` stage reserved rows for the HMRC gain
bands (``cgt_support_split`` replaced it in microcosm#1045): whole FRS
households copied into the SPI channel, one carrier adult each. The income
stage then gives each carrier a band-conditional draw from the tape
(PolicyEngine/chronicle#280 lane).

Each band's carriers are placed by region as HMRC's Table 3.11 places the
band's taxpayers, and by sex and age band as the tape's records in the band
are (microcosm#1879). The tape cannot place them by region: it publishes its
very largest incomes as composite records, whose designatory variables, region
and age among them, are -1 (SN 9638 user guide). Table 3.11 publishes each
region-tier area's taxpayers and total income from GBP 200,000 and no finer
split, so each area's incomes above the threshold are taken as a Pareto tail
with the area's published mean, and a region's share of a band is its tail's
taxpayers in the band over the twelve areas' sum. The tape gives each band's
national split by sex, composites included, as HMRC forms each composite
within one sex. Within a sex, the split by age band reads only the records
that publish an age band. A composite publishes none, and the age the income
stage draws for it follows its State Pension receipt, which a composite shows
when any of its members had one; read at those ages, the composites would seat
mostly pension-age carriers in the top bands. A sex with too few records that
publish an age band in a band adds the bands below it, nearest first
(:data:`SPI_INCOME_BAND_AGE_SPLIT_MINIMUM_RECORDS`). A cell's
target share of a band, the region's share times the sex and age band's, is
divided by the candidates' household weight in the cell, so each cell is
seated in proportion to its target share whatever the frame holds there, and
within a cell each candidate in proportion to its household's weight.

The donors are a support channel, not created mass (microcosm#1063). Each band
seats enough donors that none weighs more than a declared maximum, at equal
weights of the band's published taxpayers over its count, and the mass they
carry is taken from the households of the funding stratum each donor was drawn
from, in proportion, exactly as the SPI support channel takes its copies' mass
from the households of their region. Total household mass and every funding
stratum's mass are conserved; the seats are drawn from identity-keyed uniforms,
so the draw can be reconstructed from the ids.

On a clone-first spine every household carries its geographic clone
(``household_clone_index``, microcosm#931). Each clone then seats its own
donors by the same walk over its own candidates, with the same seats per band,
sized on the eligible households counted in distinct source households, so
clone 0 seats exactly what a one-clone spine seats, at any clone count. Every
donor weighs its band's weight over the clone count, and each clone's regions
fund their own donors at that clone's own mass scale, the smallest its own
regions allow (microcosm#1815). So clone 0 is funded as a one-clone spine
funds it, whatever the other clones hold: its weights and funding factors are
a one-clone spine's (its weights over the clone count), and a band keeps one
donor weight within each clone. The receipt's ``mass_scale`` is the least any
clone takes, which is one only when every clone is funded in full, and each
band row's ``donor_weight`` is clone 0's. The spine's ``geographic_expand``
stage writes the column before this stage runs, 0 on every household of a
one-clone spine; a household table without it is one clone.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.source_manifest import SourceOperationSpec, SourceStageSpec
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.uk_runtime.float_tolerance import UK_FLOAT_RELATIVE_TOLERANCE
from microcosm.build.uk_runtime.geographic_clones import ladder_clone_index_column
from microcosm.build.uk_runtime.ledger_fact_vendoring import vendored_rows
from microcosm.build.uk_runtime.national_frame import (
    uk_national_frame,
    uk_time_period,
    validate_uk_national_frame,
)
from microcosm.build.uk_runtime.receipt_counts import (
    UK_DISCLOSURE_FLOOR,
    UK_WITHHELD,
    distinct_count,
    rounded_count,
    source_household_ids,
)
from microcosm.build.uk_runtime.spi_income import (
    SPI_DONOR_INCOME_YEAR,
    SPI_DONOR_VINTAGE,
    SPI_MINIMUM_RECIPIENT_AGE,
    SPI_RECIPIENT_ROLE_COLUMN,
    SPIDonorAgeModel,
    VerifiedSPIDonorIdentity,
    load_spi_donor_age_model,
    prepare_spi_donor_table,
    read_spi_donor_tape,
    verify_spi_donor_identity,
)
from microcosm.build.uk_runtime.spi_support import (
    _BENUNIT_ID_COLUMNS,
    _HOUSEHOLD_ID_COLUMNS,
    _PERSON_ID_COLUMNS,
    BASE_FRS_SUPPORT_CHANNEL,
    HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN,
    SPI_SYNTHETIC_SUPPORT_CHANNEL,
    _clone_support_frame,
    _exact_total_correction,
    support_channel_column,
    support_source_id_column,
)
from microcosm.build.uk_runtime.support_channel_names import (
    HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR,
    PERSON_IS_SPI_INCOME_BAND_CARRIER,
    SPI_INCOME_BAND_CAPPED_SEATING,
    SPI_INCOME_BAND_DONOR_CLONE_INDEX,
    SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN,
    SPI_INCOME_BAND_FULL_SEATING,
)
from microcosm.calibrate.geography_constants import UK_REGION_TIER_ENUM
from microcosm.frame import (
    Frame,
    MassChangeRecord,
    WeightKind,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
    table_with_weights,
)

UK_SPI_INCOME_BAND_DONORS_STAGE_NAME = "spi_income_band_donors"
#: HMRC Income Tax liabilities statistics Table 2.5 total-income bands from
#: GBP 200,000: 200k-500k, 500k-1m, 1m-2m and 2m and over.
SPI_INCOME_BAND_DONOR_LOWER_BOUNDS: tuple[int, ...] = (
    200_000,
    500_000,
    1_000_000,
    2_000_000,
)
#: Every band seats at least this many donor households in each geographic
#: clone, and enough of them that no donor starts above the maximum weight:
#: the count is ``max(minimum, ceil(published taxpayers / maximum weight))``,
#: and every donor of the band weighs the published taxpayers over the clone
#: count times the count.
SPI_INCOME_BAND_MINIMUM_DONORS = 120
SPI_INCOME_BAND_MAXIMUM_DONOR_WEIGHT = 250.0
#: Small frames: donors may take at most this share of the eligible base
#: households, counted in distinct source households so the share does not
#: depend on the clone count (the seating scale), and of any funding stratum's
#: mass (the mass scale). Both scales are one on the full frame, where the
#: published band masses are met exactly.
SPI_INCOME_BAND_MAXIMUM_DONOR_HOUSEHOLD_SHARE = 0.15
SPI_INCOME_BAND_MAXIMUM_REALLOCATION_SHARE = 0.5
#: The stratum a donor's mass is taken from: the households of its source
#: household's region, base and synthetic channel alike. Where the frame
#: carries geographic clones the stratum is the region within the donor's
#: clone, a derived stratum this declaration does not list (microcosm#931).
SPI_INCOME_BAND_FUNDING_STRATA: tuple[str, ...] = ("region",)
SPI_INCOME_BAND_DONOR_SEED = 3
#: The tape is prepared exactly as ``hmrc_spi_income_spine`` prepares it (its
#: stage-1 seed and its ONS age draw), so the propensity table and the income
#: stage's band pools read one set of donor records. The propensity reads a
#: record's age band only where the tape publishes one, so the age draw, which
#: places every State Pension recipient at or above State Pension age, does
#: not move it (microcosm#1879).
SPI_INCOME_BAND_DONOR_TAPE_SEED = 42
SPI_INCOME_BAND_DONOR_TAPE_PREPARATION = (
    "as hmrc_spi_income_spine prepares the tape: its stage-1 seed and "
    "draw_spi_donor_ages_by_population"
)
SPI_INCOME_BAND_DONOR_DRAW_SALT = "spi_income_band_donor_draw"
#: The support channel copies at clone index 1; the reserved copies sit at
#: ``SPI_INCOME_BAND_DONOR_CLONE_INDEX``, 2, the ordinal they take in the
#: copy-id table's spi_support_channel field (``support_channel_names``).
#: The id rule the stage manifest restates (microcosm#931).
SPI_INCOME_BAND_DONOR_ID_REMAPPING = (
    "copy-id table field spi_support_channel; a donor takes every entity id + "
    "2 x the field's radix (10**11), and its source is read from its source-id "
    "columns, never from the id"
)
SPI_INCOME_BAND_TAXPAYER_RESOURCE = "hmrc_itl_taxpayer_counts.json"
SPI_INCOME_BAND_TAXPAYER_MEASURE = "total_taxpayer_count"
SPI_INCOME_BAND_TAXPAYER_PERIOD = "build_period_tax_year"
#: The income stage draws only for claimants and partners (uk-data#504), so a
#: carrier is one: a dependant aged 16 to 19 would keep its twin's values.
SPI_INCOME_BAND_DONOR_CANDIDATES = (
    "raw FRS base channel claimants and partners (is_uc_claimant) aged 16 and over"
)
#: Where each band's carriers are placed (microcosm#1879): Table 3.11 of the
#: tape's tax year, the open top range of total income for each region-tier
#: area, gives the regions; the tape gives the sex and age bands.
SPI_INCOME_BAND_REGION_RESOURCE = "hmrc_spi_table_3_11_regional_top_range_rows.json"
SPI_INCOME_BAND_REGION_PERIOD = SPI_DONOR_INCOME_YEAR
SPI_INCOME_BAND_REGION_THRESHOLD = 200_000
SPI_INCOME_BAND_REGION_COUNT_MEASURE = "total_income_count"
SPI_INCOME_BAND_REGION_AMOUNT_MEASURE = "total_income_amount"
SPI_INCOME_BAND_REGION_SHARE = (
    "each region-tier area's Table 3.11 taxpayers N and total income Y from "
    "GBP 200,000; a Pareto tail from 200,000 with index a = m / (m - 200,000), "
    "m = Y / N; the area's band taxpayers N x ((200,000 / lower) ** a - "
    "(200,000 / upper) ** a), the open band without the upper term; a region's "
    "share is its band taxpayers over the twelve areas' sum"
)
#: The fewest records that publish an age band from which one sex's age split
#: in a band is read. A sex with fewer in the band adds the bands below it,
#: nearest first, down to the first band. The income stage's band pools narrow
#: to an age band at the same count (SPI_SPINE_BAND_DONOR_AGE_POOL_MINIMUM).
SPI_INCOME_BAND_AGE_SPLIT_MINIMUM_RECORDS = 20
SPI_INCOME_BAND_SEX_AGE_SHARE = (
    f"SPI {SPI_DONOR_VINTAGE} FACT-weighted national share of the band by sex, "
    "every record with a sex counted, composites included, times within the sex "
    "the FACT-weighted share by age band of the sex's records that publish an "
    "age band (never a composite); a sex with fewer than "
    f"{SPI_INCOME_BAND_AGE_SPLIT_MINIMUM_RECORDS} such records in the band adds "
    "the bands below it, nearest first, down to the first band, until it has "
    "that many; a record without a sex is left out"
)
SPI_INCOME_BAND_DONOR_PROPENSITY = (
    "target share of the band in the candidate's region, sex and age band (the "
    "region's share x the sex and age band's share) over the candidates' "
    "household weight in that cell within the candidate's geographic clone"
)
SPI_INCOME_BAND_DONOR_COUNT_RULE = (
    "max(minimum_donors_per_band, ceil(published band taxpayers / "
    "maximum_donor_weight))"
)
SPI_INCOME_BAND_DONOR_WEIGHT_RULE = (
    "published band taxpayers / (geographic clone count x one clone's band donor "
    "count), equal within a band"
)
SPI_INCOME_BAND_DONOR_DRAW = (
    "weighted_without_replacement_identity_keyed within each geographic clone "
    "(a spine without household_clone_index is one clone): Efraimidis-Spirakis "
    "keys log(u) / (household weight x propensity) on "
    "stable_identity_uniforms(person_id, seed, salt:band); the largest keys are "
    "seated, one carrier per household, the highest band first"
)
SPI_INCOME_BAND_DONOR_FUNDING = (
    "stratum reallocation per geographic clone: every incumbent household of "
    "the stratum a donor's source household belongs to, in the donor's clone, "
    "is scaled by 1 - donor mass / stratum mass"
)
SPI_INCOME_BAND_DONOR_SEATING_SCALE = (
    "min(1, maximum_donor_household_share x eligible base source households / "
    "expected donor count of one geographic clone); band counts floored, at "
    "least one per band"
)
SPI_INCOME_BAND_DONOR_MASS_SCALE = (
    "min(1, min over the funding strata of a geographic clone of "
    "maximum_reallocation_share x stratum mass / seated donor mass), taken "
    "within each geographic clone; one scale for every band of a clone"
)
#: The mass-change record's reason. It is hashed into the frame's content
#: identity and restated by the release input coverage manifest, so it stays
#: byte for byte as it was before the stage seated per clone: every clone's
#: regions conserve their mass, so every region does.
SPI_INCOME_BAND_DONOR_MASS_CHANGE_REASON = (
    "Reallocate the published HMRC Table 2.5 taxpayer mass of each total-income "
    "band from GBP 200,000 from the households of each donor's region to its "
    "income band donor support rows; every region's household mass and the "
    "total national mass are conserved."
)
#: Age bands for the propensity table: the tape's own AGERANGE cut points,
#: with the open 75-and-over band absorbing the oldest respondents.
SPI_INCOME_BAND_PROPENSITY_AGE_BANDS: tuple[tuple[int, int], ...] = (
    (16, 25),
    (25, 35),
    (35, 45),
    (45, 55),
    (55, 65),
    (65, 75),
    (75, 1_000),
)
UK_SPI_INCOME_BAND_DONOR_OUTPUT_COLUMNS = (
    HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR,
    SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN,
    PERSON_IS_SPI_INCOME_BAND_CARRIER,
)
#: How the receipt records the seating scale: an exact scale below one gives
#: back the eligible count, so the receipt says only whether the household
#: share's cap bound (UKDS disclosure control).
#: The relative tolerance ``funding_within_share`` holds every funding factor
#: to: the stage gates' float tolerance, eight units in the last place
#: (``float_tolerance``, which ``stage_health`` reads too; microcosm#1815).
SPI_INCOME_BAND_FUNDING_RELATIVE_TOLERANCE = float(UK_FLOAT_RELATIVE_TOLERANCE)
#: How far, relative to the reallocated mass, ``funding_matches_bands`` lets
#: the funding strata's and the bands' donor mass each sit from it: the stage
#: gate's declared ``maximum_relative_mass_deviation`` (a test holds the two
#: equal), or the float tolerance where the declared deviation is finer than
#: it.
SPI_INCOME_BAND_FUNDING_MASS_TOLERANCE = max(
    1e-9, SPI_INCOME_BAND_FUNDING_RELATIVE_TOLERANCE
)
#: Each band's donors and carriers in distinct source households: a full
#: seating's receipt leaves them out, and a capped seating's gives them,
#: rounded, as ``donor_households`` and ``carriers``.
_BAND_SOURCE_COUNT_KEYS = ("donor_source_households", "carrier_source_households")


@dataclass(frozen=True)
class UKSPIIncomeBandDonorResult:
    """Frame with the reserved band rows and the receipt the gate reads.

    The result keeps the stage's exact figures, and :meth:`evidence` writes
    the receipt from them (microcosm#931). The exact figures stay out of the
    repr, and the receipt gives each in its seating's form: ``seating_scale``
    as full or capped; the band rows' counts in source households
    (``donor_source_households``, ``carrier_source_households``) only through
    the capped form; each funding row's incumbent mass, donor mass and factor
    never. The repr leaves out the frame as well. ``expected_donor_count`` is
    the plan's.

    Every receipt counts these in distinct source households and rounds them
    (``receipt_counts``): ``eligible_households``, each band row's
    ``eligible_households`` (clone 0's, which a one-clone spine counts
    alike), the funding rows' ``donor_households`` and
    ``carrier_region_counts``. A full seating seats every band's plan, so the
    receipt gives the band rows' ``donor_households`` and ``carriers``,
    ``donor_count`` and ``reallocated_mass`` exact, and a band row's
    ``carrier_mean_age`` is withheld below three carrier source households or
    three seats per clone. A capped seating's receipt gives each band's donors
    and carriers, and ``donor_count``, in rounded distinct source households,
    withholds each band's ``weighted_taxpayers`` and ``carrier_mean_age`` and
    the ``reallocated_mass``, and leaves each band's ``carrier_regions`` out.
    At every seating the funding rows keep each stratum and its rounded
    donors and withhold its masses and factor, and two booleans give the
    funding: ``funding_within_share``, every factor at least one less the
    declared reallocation share, to the gate's relative tolerance
    (:data:`SPI_INCOME_BAND_FUNDING_RELATIVE_TOLERANCE`); and
    ``funding_matches_bands``, the funding strata and the bands each carrying
    the reallocated mass (:data:`SPI_INCOME_BAND_FUNDING_MASS_TOLERANCE`).
    """

    frame: Frame = field(repr=False)
    band_rows: tuple[Mapping[str, object], ...] = field(repr=False)
    funding_rows: tuple[Mapping[str, object], ...] = field(repr=False)
    minimum_donors_per_band: int
    maximum_donor_weight: float
    maximum_donor_household_share: float
    maximum_reallocation_share: float
    seating_scale: float = field(repr=False)
    mass_scale: float
    clone_mass_scales: tuple[float, ...] = field(repr=False)
    eligible_households: int | str
    expected_donor_count: int
    donor_count: int = field(repr=False)
    donor_source_households: int = field(repr=False)
    reallocated_mass: float = field(repr=False)
    funding_within_share: bool
    funding_matches_bands: bool
    old_total: float
    new_total: float
    seed: int
    sample_fraction: float
    taxpayer_period: int
    carrier_region_counts: Mapping[str, int | str]
    propensity_cells: int
    # Each band's target share by region, from published Table 3.11 shares:
    # what each band's carriers are placed by, beside where they landed.
    band_region_targets: Mapping[str, Mapping[str, float]]
    clone_count: int
    funding_strata: tuple[str, ...]

    def evidence(self) -> dict[str, object]:
        full = self.seating_scale >= 1.0
        return {
            "stage": UK_SPI_INCOME_BAND_DONORS_STAGE_NAME,
            "minimum_donors_per_band": self.minimum_donors_per_band,
            "maximum_donor_weight": self.maximum_donor_weight,
            "maximum_donor_household_share": self.maximum_donor_household_share,
            "maximum_reallocation_share": self.maximum_reallocation_share,
            "clone_count": self.clone_count,
            "funding_strata": list(self.funding_strata),
            "seating_scale": (
                SPI_INCOME_BAND_FULL_SEATING if full else SPI_INCOME_BAND_CAPPED_SEATING
            ),
            "mass_scale": self.mass_scale,
            "sample_fraction": self.sample_fraction,
            "eligible_households": self.eligible_households,
            "expected_donor_count": self.expected_donor_count,
            "donor_count": (
                self.donor_count
                if full
                else rounded_count(self.donor_source_households)
            ),
            "reallocated_mass": self.reallocated_mass if full else UK_WITHHELD,
            "funding_within_share": self.funding_within_share,
            "funding_matches_bands": self.funding_matches_bands,
            "mass": {"old_total": self.old_total, "new_total": self.new_total},
            "draw": {"seed": self.seed, "salt": SPI_INCOME_BAND_DONOR_DRAW_SALT},
            "taxpayer_count_resource": SPI_INCOME_BAND_TAXPAYER_RESOURCE,
            "taxpayer_count_period": self.taxpayer_period,
            "propensity": SPI_INCOME_BAND_DONOR_PROPENSITY,
            "propensity_cells": self.propensity_cells,
            "region_share_resource": SPI_INCOME_BAND_REGION_RESOURCE,
            "band_region_targets": {
                band: dict(shares) for band, shares in self.band_region_targets.items()
            },
            "bands": [_band_receipt(row, full=full) for row in self.band_rows],
            "funding": [_funding_receipt(row) for row in self.funding_rows],
            "carrier_region_counts": dict(self.carrier_region_counts),
        }


def _band_receipt(row: Mapping[str, object], *, full: bool) -> dict[str, object]:
    """A band row as the receipt gives it, at full or capped seating.

    At full seating, the row as the stage counted it, without its counts in
    source households. At capped seating, its donors and carriers in rounded
    distinct source households; its weighted taxpayers and its carriers' mean
    age withheld; its carriers' regions left out.
    """

    if full:
        return {
            key: value
            for key, value in row.items()
            if key not in _BAND_SOURCE_COUNT_KEYS
        }
    return {
        "lower_bound": row["lower_bound"],
        "expected_donor_households": row["expected_donor_households"],
        "donor_households": rounded_count(int(row["donor_source_households"])),
        "carriers": rounded_count(int(row["carrier_source_households"])),
        "eligible_households": row["eligible_households"],
        "planned_donor_weight": row["planned_donor_weight"],
        "donor_weight": row["donor_weight"],
        "weighted_taxpayers": UK_WITHHELD,
        "published_taxpayers": row["published_taxpayers"],
        "carrier_mean_age": UK_WITHHELD,
    }


def _funding_receipt(row: Mapping[str, object]) -> dict[str, object]:
    """A funding row as the receipt gives it at every seating: the stratum and
    its rounded donor households, its masses and factor withheld."""

    return {
        "stratum": row["stratum"],
        "donor_households": row["donor_households"],
        "incumbent_mass": UK_WITHHELD,
        "donor_mass": UK_WITHHELD,
        "factor": UK_WITHHELD,
    }


def spi_income_band_donor_plan(
    band_taxpayers: Mapping[int, float],
    *,
    minimum_donors: int = SPI_INCOME_BAND_MINIMUM_DONORS,
    maximum_donor_weight: float = SPI_INCOME_BAND_MAXIMUM_DONOR_WEIGHT,
) -> dict[int, tuple[int, float]]:
    """Each band's donor count and equal donor weight on the full frame.

    The count is the smallest that keeps every donor at or below the maximum
    weight, and never below the minimum; the weight is the band's published
    taxpayers over that count, so the band's donors carry its published mass.
    """

    if not isinstance(minimum_donors, int) or minimum_donors <= 0:
        raise ValueError("minimum_donors must be a positive integer.")
    if not np.isfinite(maximum_donor_weight) or maximum_donor_weight <= 0.0:
        raise ValueError("maximum_donor_weight must be positive.")
    plan: dict[int, tuple[int, float]] = {}
    for band in sorted(int(value) for value in band_taxpayers):
        taxpayers = float(band_taxpayers[band])
        if not np.isfinite(taxpayers) or taxpayers <= 0.0:
            raise ValueError(
                f"SPI income band donors need positive published taxpayers; the "
                f"band from {band} carries {taxpayers!r}."
            )
        count = max(minimum_donors, math.ceil(taxpayers / maximum_donor_weight))
        weight = taxpayers / count
        if not 0.0 < weight <= maximum_donor_weight * (1.0 + 1e-12):
            raise ValueError(
                f"SPI income band donor weight {weight!r} for the band from {band} "
                f"is outside (0, {maximum_donor_weight}]."
            )
        plan[band] = (count, weight)
    return plan


def spi_income_band_donor_seats(
    plan: Mapping[int, tuple[int, float]],
    *,
    eligible_households: int,
    maximum_donor_household_share: float = (
        SPI_INCOME_BAND_MAXIMUM_DONOR_HOUSEHOLD_SHARE
    ),
) -> tuple[float, dict[int, int]]:
    """The seating scale and each band's seats on a frame of this size.

    The scale is one while the planned donors fit inside the declared share of
    the eligible base households; below that every band's count is scaled
    alike and floored, never below one, so a small frame keeps every band
    without copying most of its households. The stage counts the eligible
    households in distinct source households, so a frame's geographic clones
    count once and every clone takes these seats (microcosm#931).
    """

    expected = sum(count for count, _ in plan.values())
    if eligible_households <= 0:
        raise ValueError("SPI income band donors found no eligible base household.")
    scale = min(1.0, maximum_donor_household_share * eligible_households / expected)
    if scale >= 1.0:
        return 1.0, {band: count for band, (count, _) in plan.items()}
    return scale, {
        band: max(1, math.floor(count * scale)) for band, (count, _) in plan.items()
    }


def age_band_lower_bound(ages: np.ndarray) -> np.ndarray:
    """Map ages to the propensity table's age-band lower bounds."""

    lowers = np.asarray([low for low, _ in SPI_INCOME_BAND_PROPENSITY_AGE_BANDS])
    index = np.clip(np.searchsorted(lowers, ages, side="right") - 1, 0, len(lowers) - 1)
    return lowers[index]


def income_band_lower_bound(
    total_income: np.ndarray,
    *,
    lower_bounds: Sequence[int] = SPI_INCOME_BAND_DONOR_LOWER_BOUNDS,
) -> np.ndarray:
    """Band lower bound for each total income, or 0 below the first band."""

    lowers = np.asarray(sorted(int(value) for value in lower_bounds), dtype=float)
    index = np.searchsorted(lowers, np.asarray(total_income, dtype=float), side="right")
    result = np.zeros(len(total_income), dtype=float)
    positive = index > 0
    result[positive] = lowers[index[positive] - 1]
    return result


def load_hmrc_itl_band_taxpayers(
    build_period: int,
    *,
    lower_bounds: Sequence[int] = SPI_INCOME_BAND_DONOR_LOWER_BOUNDS,
) -> dict[int, float]:
    """Published Table 2.5 taxpayers per reserved band for the build tax year.

    Read through the vendored resource so a copy that lags the feed pin refuses
    before a weight is set; the build year's row is HMRC's own projection for
    that year (the 2023-24 outturn for a 2023 build).
    """

    taxpayers: dict[int, float] = {}
    for lower in lower_bounds:
        rows = vendored_rows(
            SPI_INCOME_BAND_TAXPAYER_RESOURCE,
            measure_id=SPI_INCOME_BAND_TAXPAYER_MEASURE,
            period_type="tax_year",
            period_value=int(build_period),
            dimensions={"total_income_lower_bound": int(lower)},
        )
        if len(rows) != 1:
            raise ValueError(
                f"{SPI_INCOME_BAND_TAXPAYER_RESOURCE} must carry exactly one "
                f"{SPI_INCOME_BAND_TAXPAYER_MEASURE} row for the band from "
                f"{lower} in tax year {build_period}; found {len(rows)}."
            )
        value = float(rows[0]["value"])
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(
                f"Table 2.5 taxpayers for the band from {lower} in tax year "
                f"{build_period} must be positive, got {value!r}."
            )
        taxpayers[int(lower)] = value
    return taxpayers


#: The propensity table's columns: one row per band and cell (region, sex, age
#: band) with a positive target share.
SPI_INCOME_BAND_TARGET_COLUMNS: tuple[str, ...] = (
    "region",
    "gender",
    "age_band",
    "band",
    "region_share",
    "sex_age_share",
    "target_share",
)
_SPI_BAND_SEXES = ("MALE", "FEMALE")


def _band_intervals(lower_bounds: Sequence[int]) -> list[tuple[int, int | None]]:
    """Each band as ``(lower, upper)``, the top band open (``upper`` None)."""

    bounds = sorted(int(lower) for lower in lower_bounds)
    if not bounds or len(set(bounds)) != len(bounds):
        raise ValueError("SPI income band lower bounds must be distinct and given.")
    return [
        (lower, bounds[position + 1] if position + 1 < len(bounds) else None)
        for position, lower in enumerate(bounds)
    ]


def spi_income_band_region_shares(
    rows: Sequence[Mapping[str, object]] | None = None,
    *,
    lower_bounds: Sequence[int] = SPI_INCOME_BAND_DONOR_LOWER_BOUNDS,
) -> pd.DataFrame:
    """Each region's share of each reserved band's taxpayers, from Table 3.11.

    ``rows`` are Table 3.11 rows of the tape's tax year: each region-tier
    area's taxpayers and total income from GBP 200,000, read from the packaged
    resource when not given. Table 3.11 splits the range no further, so each
    area's incomes above the threshold are taken as a Pareto tail with the
    area's published mean ``m``: its index is ``m / (m - 200,000)``, and its
    taxpayers in a band ``[lower, upper)`` are its taxpayers in the range
    times ``(200,000 / lower) ** index - (200,000 / upper) ** index``, the open
    top band without the second term. A region's share of a band is its
    taxpayers in the band over the twelve areas' sum. The shares only place a
    band's carriers; Table 2.5 sets the band's mass.
    """

    if rows is None:
        rows = vendored_rows(
            SPI_INCOME_BAND_REGION_RESOURCE,
            period_type="tax_year",
            period_value=SPI_INCOME_BAND_REGION_PERIOD,
        )
    threshold = float(SPI_INCOME_BAND_REGION_THRESHOLD)
    intervals = _band_intervals(lower_bounds)
    if intervals[0][0] < threshold:
        raise ValueError(
            "SPI income band region shares need every band at or above the "
            "Table 3.11 range from GBP 200,000."
        )
    measures = (
        SPI_INCOME_BAND_REGION_COUNT_MEASURE,
        SPI_INCOME_BAND_REGION_AMOUNT_MEASURE,
    )
    values: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        geography = row.get("geography")
        code = str(geography.get("id")) if isinstance(geography, Mapping) else ""
        measure = str(row.get("measure_id"))
        if code not in UK_REGION_TIER_ENUM or measure not in measures:
            raise ValueError(
                f"{SPI_INCOME_BAND_REGION_RESOURCE} rows must be the twelve "
                f"region-tier areas' {' and '.join(measures)}; got {measure!r} "
                f"for {code!r}."
            )
        values.setdefault((code, measure), []).append(float(row["value"]))  # type: ignore[arg-type]
    tails: dict[str, tuple[float, float]] = {}
    for code, region in UK_REGION_TIER_ENUM.items():
        count, amount = (values.get((code, measure), []) for measure in measures)
        if len(count) != 1 or len(amount) != 1:
            raise ValueError(
                f"{SPI_INCOME_BAND_REGION_RESOURCE} must carry exactly one "
                f"taxpayer count and one total income for {code}."
            )
        taxpayers, income = count[0], amount[0]
        if not (math.isfinite(taxpayers) and math.isfinite(income)) or not (
            taxpayers > 0.0
        ):
            raise ValueError(
                f"Table 3.11 taxpayers from GBP 200,000 in {code} must be positive."
            )
        mean = income / taxpayers
        if not mean > threshold:
            raise ValueError(
                f"Table 3.11 mean income from GBP 200,000 in {code} must exceed "
                "GBP 200,000 for a Pareto tail."
            )
        tails[region] = (taxpayers, mean / (mean - threshold))
    shares: list[dict[str, object]] = []
    for lower, upper in intervals:
        band_taxpayers = {
            region: taxpayers
            * (
                (threshold / lower) ** index
                - (0.0 if upper is None else (threshold / upper) ** index)
            )
            for region, (taxpayers, index) in tails.items()
        }
        total = math.fsum(band_taxpayers.values())
        if not total > 0.0:
            raise ValueError(f"Table 3.11 places no taxpayer in the band from {lower}.")
        shares.extend(
            {
                "region": region,
                "band": lower,
                "region_share": band_taxpayers[region] / total,
            }
            for region in sorted(band_taxpayers)
        )
    return pd.DataFrame(shares, columns=["region", "band", "region_share"])


def spi_income_band_sex_age_shares(
    donor: pd.DataFrame,
    *,
    lower_bounds: Sequence[int] = SPI_INCOME_BAND_DONOR_LOWER_BOUNDS,
    minimum_records: int = SPI_INCOME_BAND_AGE_SPLIT_MINIMUM_RECORDS,
) -> pd.DataFrame:
    """The tape's national FACT-weighted share of each band by sex and age band.

    ``donor`` is the prepared tape (:func:`prepare_spi_donor_table`): ``age``
    drawn within the published range, ``is_composite``, ``gender``, ``FACT``
    and ``total_income`` (TEI + TII as published). Every record in the band
    counts, whatever its region.

    A band's share of a sex is the FACT share of every record in the band
    with that sex, composites included: HMRC forms each composite within one
    sex. Within a sex, the split by age band reads only the records that
    publish an age band. A composite publishes none, and its drawn age follows
    its State Pension receipt, which a composite shows when any of its members
    had one (microcosm#1879). A sex with fewer than ``minimum_records`` such
    records in the band adds the bands below it, nearest first, down to the
    first band, until it has that many; its age split is then that of the
    records from the lowest band added up to the band's own upper bound. A
    record without a sex is left out and the band's other shares renormalised.
    """

    if (
        isinstance(minimum_records, bool)
        or not isinstance(minimum_records, int)
        or minimum_records <= 0
    ):
        raise ValueError("minimum_records must be a positive integer.")
    required = ("age", "gender", "FACT", "total_income", "is_composite")
    missing = sorted(set(required) - set(donor.columns))
    if missing:
        raise ValueError(f"SPI band shares need donor columns {missing}.")
    frame = pd.DataFrame(
        {
            "gender": donor["gender"].astype(str).to_numpy(),
            "age_band": age_band_lower_bound(donor["age"].to_numpy(dtype=float)),
            "band": income_band_lower_bound(
                donor["total_income"].to_numpy(dtype=float),
                lower_bounds=lower_bounds,
            ),
            "weight": donor["FACT"].to_numpy(dtype=float),
        }
    )
    sexed = frame["gender"].isin(_SPI_BAND_SEXES).to_numpy()
    # Records whose age band the tape publishes: never a composite.
    published_age = ~donor["is_composite"].to_numpy(dtype=bool)
    record_band = frame["band"].to_numpy(dtype=float)
    ascending = sorted(int(value) for value in lower_bounds)
    shares: list[dict[str, object]] = []
    for lower in lower_bounds:
        position = ascending.index(int(lower))
        in_band = (frame["band"] == int(lower)).to_numpy()
        if not in_band.any():
            raise ValueError(
                f"The SPI donor tape carries no record with total income from "
                f"{lower}; the band cannot be reserved."
            )
        sex_weight = (
            frame.loc[in_band & sexed].groupby("gender", sort=True)["weight"].sum()
        )
        sex_weight = sex_weight.loc[sex_weight > 0.0]
        sex_total = math.fsum(sex_weight.to_numpy(dtype=float))
        if not sex_total > 0.0:
            raise ValueError(
                "The SPI donor tape carries no record with a sex and total "
                f"income from {lower}; the band cannot be placed."
            )
        for gender, weight_of_sex in sex_weight.items():
            aged = (
                published_age
                & (frame["gender"] == gender).to_numpy()
                & (frame["weight"] > 0.0).to_numpy()
            )
            # Widen down from the band, nearest band first, until the sex has
            # the minimum count of records that publish an age band.
            start = position
            while True:
                pool = aged & np.isin(record_band, ascending[start : position + 1])
                if int(pool.sum()) >= minimum_records or start == 0:
                    break
                start -= 1
            age_weight = frame.loc[pool].groupby("age_band", sort=True)["weight"].sum()
            age_total = math.fsum(age_weight.to_numpy(dtype=float))
            if not age_total > 0.0:
                raise ValueError(
                    f"The SPI donor tape carries no {gender} record that publishes "
                    f"an age band with total income from {ascending[0]}; the band "
                    f"from {lower} cannot be placed by age."
                )
            sex_share = float(weight_of_sex) / sex_total
            shares.extend(
                {
                    "gender": str(gender),
                    "age_band": int(age_band),
                    "band": int(lower),
                    "sex_age_share": sex_share * (float(value) / age_total),
                }
                for age_band, value in age_weight.items()
                if value > 0.0
            )
    return pd.DataFrame(shares, columns=["gender", "age_band", "band", "sex_age_share"])


def spi_income_band_propensity(
    donor: pd.DataFrame,
    *,
    lower_bounds: Sequence[int] = SPI_INCOME_BAND_DONOR_LOWER_BOUNDS,
    region_shares: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The propensity table: each band's target share by region, sex and age band.

    A cell's target share of a band is the region's share of the band
    (:func:`spi_income_band_region_shares`, Table 3.11, read from the packaged
    resource when not given) times the tape's national share of the band in
    the cell's sex and age band (:func:`spi_income_band_sex_age_shares`), so a
    band's target shares sum to one. One row per band and cell with a
    positive target share. The table reads published shares and the tape,
    never the frame: the stage divides a cell's target share by the
    candidates' household weight in the cell (``_candidate_propensity``).
    """

    if region_shares is None:
        region_shares = spi_income_band_region_shares(lower_bounds=lower_bounds)
    missing = sorted({"region", "band", "region_share"} - set(region_shares.columns))
    if missing:
        raise ValueError(f"SPI income band region shares need columns {missing}.")
    regions = pd.DataFrame(
        {
            "region": region_shares["region"].astype(str).to_numpy(),
            "band": region_shares["band"].astype(int).to_numpy(),
            "region_share": region_shares["region_share"].to_numpy(dtype=float),
        }
    )
    share = regions["region_share"].to_numpy(dtype=float)
    if not np.isfinite(share).all() or (share < 0.0).any():
        raise ValueError(
            "SPI income band region shares must be finite and non-negative."
        )
    if regions.duplicated(["region", "band"]).any():
        raise ValueError("SPI income band region shares repeat a region within a band.")
    table = spi_income_band_sex_age_shares(donor, lower_bounds=lower_bounds).merge(
        regions.loc[regions["region_share"] > 0.0], on="band", how="inner"
    )
    table["target_share"] = table["region_share"] * table["sex_age_share"]
    for lower in lower_bounds:
        if not (table["band"] == int(lower)).any():
            raise ValueError(
                "SPI income band region shares place no region in the band "
                f"from {lower}."
            )
    return (
        table.loc[:, list(SPI_INCOME_BAND_TARGET_COLUMNS)]
        .sort_values(["band", "region", "gender", "age_band"], kind="stable")
        .reset_index(drop=True)
    )


def spi_income_band_donor_propensity(
    raw: pd.DataFrame,
    *,
    age_model: SPIDonorAgeModel,
    tape_seed: int = SPI_INCOME_BAND_DONOR_TAPE_SEED,
    region_shares: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The stage's propensity table from the raw tape and Table 3.11.

    One preparation for the stage and for the identity receipt that reruns
    it: the income stage's seed and age draw, then the band shares.
    """

    donor = prepare_spi_donor_table(raw, seed=tape_seed, age_model=age_model)
    return spi_income_band_propensity(
        donor,
        lower_bounds=SPI_INCOME_BAND_DONOR_LOWER_BOUNDS,
        region_shares=region_shares,
    )


def _candidate_propensity(
    candidates: pd.DataFrame,
    propensity: pd.DataFrame,
    *,
    band: int,
    weights: np.ndarray,
    clones: np.ndarray,
) -> np.ndarray:
    """Each candidate's propensity for the band.

    Its cell's target share of the band over the candidates' household weight
    in the cell (region, sex, age band) within its geographic clone. A clone's
    rates in a cell then sum to the cell's target share, so the walk seats
    each cell in proportion to its target share and, within a cell, each
    candidate in proportion to its household's weight. A cell without
    candidate weight takes no seat.
    """

    cell_columns = ["region", "gender", "age_band"]
    missing = sorted({*cell_columns, "band", "target_share"} - set(propensity.columns))
    if missing:
        raise ValueError(f"The SPI band propensity table needs columns {missing}.")
    table = propensity.loc[propensity["band"] == int(band)]
    if table.duplicated(cell_columns).any():
        raise ValueError("The SPI band propensity table repeats a cell within a band.")
    target = table["target_share"].to_numpy(dtype=float)
    if not np.isfinite(target).all() or (target < 0.0).any():
        raise ValueError("SPI band target shares must be finite and non-negative.")
    lookup = table.set_index(cell_columns)["target_share"]
    cells = [
        candidates["region"].astype(str).to_numpy(),
        candidates["gender"].astype(str).to_numpy(),
        candidates["age_band"].astype(int).to_numpy(),
    ]
    share = (
        lookup.reindex(pd.MultiIndex.from_arrays(cells))
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    cell_weight = (
        pd.Series(np.asarray(weights, dtype=float))
        .groupby([np.asarray(clones), *cells], sort=False)
        .transform("sum")
        .to_numpy(dtype=float)
    )
    result = np.zeros(len(candidates), dtype=float)
    weighted = cell_weight > 0.0
    result[weighted] = share[weighted] / cell_weight[weighted]
    return result


def _band_region_targets(
    propensity: pd.DataFrame, bands: Sequence[int]
) -> dict[str, dict[str, float]]:
    """Each band's target share by region, as the receipt gives it."""

    totals = propensity.groupby(["band", "region"], sort=True)["target_share"].sum()
    return {
        str(int(band)): {
            str(region): float(value)
            for (row_band, region), value in totals.items()
            if int(row_band) == int(band)
        }
        for band in bands
    }


@fragmentation_warnings_silenced()
def stack_spi_income_band_donors(
    frame: Frame,
    *,
    propensity: pd.DataFrame,
    band_taxpayers: Mapping[int, float],
    minimum_donors: int = SPI_INCOME_BAND_MINIMUM_DONORS,
    maximum_donor_weight: float = SPI_INCOME_BAND_MAXIMUM_DONOR_WEIGHT,
    maximum_donor_household_share: float = (
        SPI_INCOME_BAND_MAXIMUM_DONOR_HOUSEHOLD_SHARE
    ),
    maximum_reallocation_share: float = SPI_INCOME_BAND_MAXIMUM_REALLOCATION_SHARE,
    seed: int = SPI_INCOME_BAND_DONOR_SEED,
    taxpayer_period: int,
    sample_fraction: float = 1.0,
) -> UKSPIIncomeBandDonorResult:
    """Seat each band's donors and fund them from their source strata.

    Carriers are claimants and partners of the raw FRS base channel aged 16
    and over, seated without replacement with probability proportional to
    their household's weight times their propensity for the band: the target
    share of their region, sex and age band (``propensity``, published region
    shares times the tape's sex and age band shares) over the candidates'
    household weight in that cell in their geographic clone. So each cell is
    seated in proportion to its target share, whatever the frame holds there,
    and within a cell by household weight rather than by the sample; a
    household is seated at most once across bands, the highest band first.
    Every copy carries the support
    channel's lineage columns at clone index 2, the synthetic flag (so the
    income stage draws for it), the donor flag, its band and one carrier flag,
    and starts at its band's equal weight. The mass the donors carry leaves the
    incumbent households of each donor's funding stratum in proportion, so the
    total and every stratum's mass are unchanged.

    Where the households carry ``household_clone_index`` (microcosm#931), the
    walk runs once in each geographic clone, over that clone's candidates,
    with the same seats and the same person-keyed uniforms; the seats come
    from the eligible households counted in distinct source households, so
    they do not depend on the clone count. Each donor weighs its band's
    weight over the clone count, and each clone's regions fund their own
    donors at the clone's own mass scale, the smallest its own regions allow,
    so each band keeps one donor weight within each clone and clone 0 is
    funded as a one-clone spine funds it (microcosm#1815).
    """

    validate_uk_national_frame(frame)
    if not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    for label, share in (
        ("maximum_donor_household_share", maximum_donor_household_share),
        ("maximum_reallocation_share", maximum_reallocation_share),
    ):
        if not np.isfinite(share) or not 0.0 < share < 1.0:
            raise ValueError(f"{label} must lie strictly between zero and one.")
    # The step joins its input's values into new tables, where no later
    # comparison of shared columns can see a raw write made before it, so it
    # compares them here, as engine_tables did for it.
    frame.check_shared_columns()
    # The household table carries its weights as a column, as the engine's
    # tables do, and gains the donor columns; the person table gains the
    # carrier flag; the benefit-unit table is only read and joined.
    household = table_with_weights(frame, "household")
    person = copy_for_pandas_writes(frame.table("person"))
    benunit = frame.table("benunit")
    household_channel = support_channel_column("household")
    person_channel = support_channel_column("person")
    for column, table, label in (
        (household_channel, household, "household"),
        (person_channel, person, "person"),
        ("region", household, "household"),
        ("age", person, "person"),
        ("gender", person, "person"),
        (SPI_RECIPIENT_ROLE_COLUMN, person, "person"),
    ):
        if column not in table.columns:
            raise ValueError(
                f"SPI income band donors require {label} column {column!r}; "
                "run the stage after spi_support_channel."
            )
    if not pd.api.types.is_bool_dtype(person[SPI_RECIPIENT_ROLE_COLUMN].dtype):
        raise ValueError(
            f"SPI income band donors need a boolean {SPI_RECIPIENT_ROLE_COLUMN!r}."
        )
    if HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR in household.columns:
        raise ValueError("SPI income band donors were already stacked.")
    plan = spi_income_band_donor_plan(
        band_taxpayers,
        minimum_donors=minimum_donors,
        maximum_donor_weight=maximum_donor_weight,
    )
    bands = sorted(plan)
    incoming = frame.weights_for("household")
    incoming_weights = np.asarray(incoming.values, dtype=float)
    household_ids = household["household_id"].to_numpy()
    weight_by_household = pd.Series(incoming_weights, index=household_ids)
    # The geographic clone each household belongs to (one clone without the
    # index) and the survey household it was made from: the walk runs in each
    # clone, and the receipt's counts and the seats count true sources.
    clone_indices = _geographic_clone_indices(household)
    clone_count = _geographic_clone_count(clone_indices)
    clone_by_household = pd.Series(
        np.zeros(len(household), dtype=np.int64)
        if clone_indices is None
        else clone_indices,
        index=household_ids,
    )
    source_by_household = pd.Series(
        source_household_ids(household, stage=UK_SPI_INCOME_BAND_DONORS_STAGE_NAME),
        index=household_ids,
    )

    base_households = household.loc[
        household[household_channel].eq(BASE_FRS_SUPPORT_CHANNEL)
    ]
    region = base_households.set_index("household_id")["region"]
    candidates = person.loc[
        person[person_channel].eq(BASE_FRS_SUPPORT_CHANNEL)
        & person["person_household_id"].isin(set(base_households["household_id"]))
        & pd.to_numeric(person["age"], errors="coerce").ge(SPI_MINIMUM_RECIPIENT_AGE)
        & person[SPI_RECIPIENT_ROLE_COLUMN]
    ].copy()
    if candidates.empty:
        raise ValueError("SPI income band donors found no adult FRS candidates.")
    candidates["region"] = candidates["person_household_id"].map(region).astype(str)
    candidates["age_band"] = age_band_lower_bound(
        pd.to_numeric(candidates["age"], errors="coerce").to_numpy(dtype=float)
    )
    candidates = candidates.sort_values("person_id", kind="stable").reset_index(
        drop=True
    )
    candidate_ids = candidates["person_id"].to_numpy()
    candidate_households = candidates["person_household_id"].to_numpy()
    candidate_sources = (
        candidates["person_household_id"].map(source_by_household).to_numpy()
    )
    candidate_weights = (
        candidates["person_household_id"].map(weight_by_household).to_numpy(float)
    )
    if not np.isfinite(candidate_weights).all() or (candidate_weights < 0.0).any():
        raise ValueError("SPI income band donor candidates need finite weights.")
    # Each clone's candidate positions, in the person-id order above: with one
    # clone, every candidate.
    candidate_clones = (
        candidates["person_household_id"].map(clone_by_household).to_numpy(np.int64)
    )
    clone_positions = [
        np.flatnonzero(candidate_clones == clone) for clone in range(clone_count)
    ]

    # Rate of seating by weight x propensity for each band; a candidate with a
    # zero rate for every band can never be seated and is not eligible. The
    # propensity divides by the cell's weight within each clone, so a clone's
    # rates in a cell sum to the cell's target share.
    rates: dict[int, np.ndarray] = {}
    for band in bands:
        probabilities = _candidate_propensity(
            candidates,
            propensity,
            band=band,
            weights=candidate_weights,
            clones=candidate_clones,
        )
        if not np.isfinite(probabilities).all() or (probabilities < 0.0).any():
            raise ValueError("SPI band propensities must be finite and non-negative.")
        rates[band] = candidate_weights * probabilities
    any_rate = np.zeros(len(candidates), dtype=bool)
    for band in bands:
        any_rate |= rates[band] > 0.0
    # Counted in distinct source households, so the seats and the household
    # share's cap read the survey households, however many clones carry them.
    eligible_households = distinct_count(candidate_sources, any_rate)
    seating_scale, seats = spi_income_band_donor_seats(
        plan,
        eligible_households=eligible_households,
        maximum_donor_household_share=maximum_donor_household_share,
    )

    # The households and carriers seated, by id; ids differ across clones, so
    # one map serves every clone.
    selected_household: dict[int, int] = {}
    carrier_person: dict[int, int] = {}
    band_eligible: dict[int, int] = {}
    for band in sorted(bands, reverse=True):
        rate = rates[band]
        taken_before = np.fromiter(
            (int(value) in selected_household for value in candidate_households),
            dtype=bool,
            count=len(candidates),
        )
        eligible = (rate > 0.0) & ~taken_before
        found = [
            int(pd.unique(candidate_households[positions[eligible[positions]]]).size)
            for positions in clone_positions
        ]
        # The refusal names the band and, on a cloned spine, that a clone fell
        # short; it gives no count (microcosm#931).
        if any(count < seats[band] for count in found):
            raise ValueError(
                "SPI income band donors found fewer candidate households with "
                "positive weight and propensity for the band from "
                f"{band} than the band seats"
                + ("." if clone_count == 1 else " in a geographic clone.")
            )
        # The receipt's count for the band is clone 0's, in distinct source
        # households: clone 0 walks exactly what one clone walks, so the count
        # does not depend on the clone count. The refusal above reads every
        # clone's.
        first_clone = clone_positions[0]
        band_eligible[band] = distinct_count(
            candidate_sources[first_clone], eligible[first_clone]
        )
        uniforms = stable_identity_uniforms(
            candidate_ids,
            seed=seed,
            salt=f"{SPI_INCOME_BAND_DONOR_DRAW_SALT}:{band}",
        )
        # The walk, once in each clone over its own candidates.
        for positions in clone_positions:
            clone_ids = candidate_ids[positions]
            clone_households = candidate_households[positions]
            clone_eligible = eligible[positions]
            # Efraimidis-Spirakis: the largest u ** (1 / rate) are a weighted
            # draw without replacement; log(u) / rate orders them identically.
            keys = np.full(positions.size, -np.inf)
            keys[clone_eligible] = (
                np.log(
                    np.maximum(
                        uniforms[positions][clone_eligible], np.finfo(float).tiny
                    )
                )
                / rate[positions][clone_eligible]
            )
            order = np.lexsort((clone_ids, -keys))
            taken: set[int] = set()
            for position in order:
                if not clone_eligible[position]:
                    break
                household_id = int(clone_households[position])
                if household_id in taken:
                    continue
                taken.add(household_id)
                selected_household[household_id] = band
                carrier_person[int(clone_ids[position])] = band
                if len(taken) == seats[band]:
                    break
            if len(taken) != seats[band]:
                raise ValueError(
                    "SPI income band donors could not seat every seat of the band "
                    f"from {band}"
                    + ("." if clone_count == 1 else " in a geographic clone.")
                )

    selected_ids = set(selected_household)
    # The donors are copies of base households, minted at ordinal 2 of the
    # copy-id table's spi_support_channel field; each donor's source is the
    # {entity}_source_id the copy carries (microcosm#931).
    donor_household = _clone_support_frame(
        household.loc[household["household_id"].isin(selected_ids)],
        entity="household",
        id_columns=_HOUSEHOLD_ID_COLUMNS,
        channel=SPI_SYNTHETIC_SUPPORT_CHANNEL,
        clone_index=SPI_INCOME_BAND_DONOR_CLONE_INDEX,
    )
    donor_person = _clone_support_frame(
        person.loc[person["person_household_id"].isin(selected_ids)],
        entity="person",
        id_columns=_PERSON_ID_COLUMNS,
        channel=SPI_SYNTHETIC_SUPPORT_CHANNEL,
        clone_index=SPI_INCOME_BAND_DONOR_CLONE_INDEX,
    )
    selected_benunits = set(
        person.loc[
            person["person_household_id"].isin(selected_ids), "person_benunit_id"
        ]
    )
    donor_benunit = _clone_support_frame(
        benunit.loc[benunit["benunit_id"].isin(selected_benunits)],
        entity="benunit",
        id_columns=_BENUNIT_ID_COLUMNS,
        channel=SPI_SYNTHETIC_SUPPORT_CHANNEL,
        clone_index=SPI_INCOME_BAND_DONOR_CLONE_INDEX,
    )
    source_household = donor_household[support_source_id_column("household")].to_numpy(
        dtype="int64"
    )
    donor_band = np.asarray(
        [selected_household[int(value)] for value in source_household], dtype=float
    )
    household[HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR] = False
    household[SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN] = 0.0
    donor_household[HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN] = True
    donor_household[HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR] = True
    donor_household[SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN] = donor_band
    person[PERSON_IS_SPI_INCOME_BAND_CARRIER] = False
    source_person = donor_person[support_source_id_column("person")].to_numpy(
        dtype="int64"
    )
    donor_person[PERSON_IS_SPI_INCOME_BAND_CARRIER] = np.isin(
        source_person, np.asarray(list(carrier_person), dtype="int64")
    )
    if int(donor_person[PERSON_IS_SPI_INCOME_BAND_CARRIER].sum()) != len(
        selected_household
    ):
        raise ValueError("SPI income band donors lost a carrier in the copy.")

    # Funding: the donors' mass leaves the incumbent households of each donor's
    # stratum in proportion (the SPI support channel's own rule), so no mass is
    # created and every stratum keeps its mass. A clone's donors share the
    # band's mass with every other clone's, and a stratum is a region within a
    # clone, so every clone keeps its own regions' mass. Each clone takes the
    # mass scale its own strata allow, the smallest of them, so a clone is
    # funded as a one-clone spine funds it, whatever the other clones hold
    # (microcosm#1815): a band keeps one donor weight within each clone.
    clone_weight = {band: plan[band][1] / clone_count for band in bands}
    planned_weights = np.asarray(
        [clone_weight[int(value)] for value in donor_band], dtype=float
    )
    incumbent_strata = _funding_strata(household)
    donor_strata = _funding_strata(donor_household)
    incumbent_mass = (
        pd.Series(incoming_weights).groupby(incumbent_strata.to_numpy()).sum()
    )
    donor_mass = pd.Series(planned_weights).groupby(donor_strata.to_numpy()).sum()
    unfunded = sorted(set(donor_mass.index) - set(incumbent_mass.index))
    if unfunded or not (incumbent_mass.reindex(donor_mass.index) > 0.0).all():
        raise ValueError(
            "SPI income band donors were drawn from a stratum without incumbent "
            f"mass: {unfunded}."
        )
    capacity = (
        maximum_reallocation_share
        * incumbent_mass.reindex(donor_mass.index)
        / donor_mass
    )
    donor_clone = _geographic_clone_indices(donor_household)
    if donor_clone is None:
        donor_clone = np.zeros(len(donor_household), dtype=np.int64)
    stratum_clone = (
        pd.Series(donor_clone)
        .groupby(donor_strata.to_numpy())
        .first()
        .reindex(donor_mass.index)
    )
    clone_scale = {
        int(clone): float(min(1.0, allowed.min()))
        for clone, allowed in capacity.groupby(stratum_clone.to_numpy())
    }
    # The least scale any clone takes: one when every clone is funded in full.
    mass_scale = float(min(clone_scale.values(), default=1.0))
    clone_mass_scales = tuple(
        clone_scale.get(clone, 1.0) for clone in range(clone_count)
    )
    donor_weights = planned_weights * np.asarray(
        [clone_scale[int(clone)] for clone in donor_clone], dtype=float
    )
    stratum_scale = stratum_clone.map(clone_scale).astype(float)
    factor_by_stratum = (
        1.0 - (donor_mass * stratum_scale / incumbent_mass.reindex(donor_mass.index))
    ).reindex(incumbent_mass.index, fill_value=1.0)
    incumbent_factor = incumbent_strata.map(factor_by_stratum).to_numpy(dtype=float)
    final_incumbent = incoming_weights * incumbent_factor
    if (final_incumbent[incoming_weights > 0.0] <= 0.0).any():
        raise ValueError("SPI income band donor funding emptied an incumbent row.")

    final_person = pd.concat([person, donor_person], ignore_index=True)
    final_benunit = pd.concat([benunit, donor_benunit], ignore_index=True)
    final_household = pd.concat([household, donor_household], ignore_index=True)
    old_total = float(incoming.total)
    final_weights = _exact_incumbent_total(
        np.r_[final_incumbent, donor_weights],
        target=old_total,
        incumbent_rows=len(final_incumbent),
    )
    new_total = float(final_weights.sum())
    receipt = MassChangeRecord(
        entity="household",
        old_total=old_total,
        new_total=new_total,
        declared_factor=1.0,
        reason=SPI_INCOME_BAND_DONOR_MASS_CHANGE_REASON,
    )
    result = uk_national_frame(
        person=final_person,
        benunit=final_benunit,
        household=final_household,
        time_period=uk_time_period(frame),
        weight_kind=WeightKind.IMPORTANCE,
        household_weights=final_weights,
        mass_log=(*frame.mass_log, receipt),
    )
    validate_uk_national_frame(result)

    # The receipt rounds its counts of survey households, counted in distinct
    # source households, since a clone's copy of a household is the same
    # survey household (UKDS disclosure control, receipt_counts): the eligible
    # counts, the funding rows' donors and the carriers per region. A band's
    # mean age is withheld below three carrier source households or three
    # seats per clone. The band rows keep their exact row counts and their
    # counts in source households beside them, and the receipt gives each in
    # the form its seating takes (UKSPIIncomeBandDonorResult.evidence).
    donor_sources = source_household_ids(
        donor_household, stage=UK_SPI_INCOME_BAND_DONORS_STAGE_NAME
    )
    by_donor = donor_household.set_index("household_id")
    carrier_rows = donor_person.loc[donor_person[PERSON_IS_SPI_INCOME_BAND_CARRIER]]
    carrier_region = (
        carrier_rows["person_household_id"].map(by_donor["region"]).astype(str)
    )
    carrier_sources = (
        carrier_rows["person_household_id"]
        .map(pd.Series(donor_sources, index=by_donor.index))
        .to_numpy()
    )
    carrier_ages = pd.to_numeric(carrier_rows["age"], errors="coerce")
    band_of_carrier = carrier_rows["person_household_id"].map(
        by_donor[SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN]
    )
    band_rows: list[dict[str, object]] = []
    for band in bands:
        mask = donor_band == band
        carriers = band_of_carrier == band
        carrier_support = distinct_count(carrier_sources, carriers.to_numpy())
        band_rows.append(
            {
                "lower_bound": band,
                "expected_donor_households": int(plan[band][0]) * clone_count,
                "donor_households": int(mask.sum()),
                "carriers": int(carriers.sum()),
                "donor_source_households": distinct_count(donor_sources, mask),
                "carrier_source_households": carrier_support,
                "eligible_households": rounded_count(band_eligible[band]),
                "planned_donor_weight": float(clone_weight[band]),
                # Clone 0's donor weight, the weight a one-clone spine gives.
                "donor_weight": float(clone_weight[band] * clone_mass_scales[0]),
                "weighted_taxpayers": float(donor_weights[mask].sum()),
                "published_taxpayers": float(band_taxpayers[band]),
                "carrier_mean_age": (
                    float(carrier_ages[carriers].mean())
                    if carrier_support >= UK_DISCLOSURE_FLOOR
                    and seats[band] >= UK_DISCLOSURE_FLOOR
                    else UK_WITHHELD
                ),
                "carrier_regions": int(carrier_region[carriers].nunique()),
            }
        )
    donor_stratum_labels = donor_strata.to_numpy()
    funding_rows = [
        {
            "stratum": str(stratum),
            "donor_households": rounded_count(
                distinct_count(donor_sources, donor_stratum_labels == stratum)
            ),
            "incumbent_mass": float(incumbent_mass[stratum]),
            "donor_mass": float(
                donor_mass.get(stratum, 0.0) * stratum_scale.get(stratum, 1.0)
            ),
            "factor": float(factor_by_stratum[stratum]),
        }
        for stratum in sorted(incumbent_mass.index, key=str)
    ]
    reallocated_mass = float(donor_weights.sum())
    carrier_region_labels = carrier_region.to_numpy()
    return UKSPIIncomeBandDonorResult(
        frame=result,
        band_rows=tuple(band_rows),
        funding_rows=tuple(funding_rows),
        minimum_donors_per_band=int(minimum_donors),
        maximum_donor_weight=float(maximum_donor_weight),
        maximum_donor_household_share=float(maximum_donor_household_share),
        maximum_reallocation_share=float(maximum_reallocation_share),
        seating_scale=float(seating_scale),
        mass_scale=mass_scale,
        clone_mass_scales=clone_mass_scales,
        eligible_households=rounded_count(eligible_households),
        expected_donor_count=int(sum(count for count, _ in plan.values()))
        * clone_count,
        donor_count=len(selected_household),
        donor_source_households=distinct_count(
            donor_sources, np.ones(len(donor_sources), dtype=bool)
        ),
        reallocated_mass=reallocated_mass,
        funding_within_share=_funding_within_share(
            funding_rows, maximum_reallocation_share=maximum_reallocation_share
        ),
        funding_matches_bands=_funding_matches_bands(
            band_rows, funding_rows, reallocated_mass=reallocated_mass
        ),
        old_total=old_total,
        new_total=new_total,
        seed=seed,
        sample_fraction=float(sample_fraction),
        taxpayer_period=int(taxpayer_period),
        carrier_region_counts={
            region: rounded_count(
                distinct_count(carrier_sources, carrier_region_labels == region)
            )
            for region in sorted(set(carrier_region_labels))
        },
        propensity_cells=int(len(propensity)),
        band_region_targets=_band_region_targets(propensity, bands),
        clone_count=clone_count,
        funding_strata=(
            *SPI_INCOME_BAND_FUNDING_STRATA,
            *(
                ()
                if clone_indices is None
                else (ladder_clone_index_column("household"),)
            ),
        ),
    )


def _funding_within_share(
    funding_rows: Sequence[Mapping[str, object]],
    *,
    maximum_reallocation_share: float,
) -> bool:
    """Whether every funding stratum kept at least one less the declared share.

    Each stratum's factor, the share of its incumbents' mass they keep, must
    lie in ``[1 - share, 1]``, the lower end to the stage gate's relative
    tolerance (:data:`SPI_INCOME_BAND_FUNDING_RELATIVE_TOLERANCE`). The gate
    reads the boolean, and holds ``1 - share`` to its declared minimum funding
    factor (microcosm#931).
    """

    floor = 1.0 - float(maximum_reallocation_share)
    return all(
        floor * (1.0 - SPI_INCOME_BAND_FUNDING_RELATIVE_TOLERANCE)
        <= float(row["factor"])
        <= 1.0
        for row in funding_rows
    )


def _funding_matches_bands(
    band_rows: Sequence[Mapping[str, object]],
    funding_rows: Sequence[Mapping[str, object]],
    *,
    reallocated_mass: float,
) -> bool:
    """Whether the bands and the funding strata each carry the reallocated mass.

    The bands carry each band's own donors' mass (its weighted taxpayers),
    the funding strata their donor mass; each sum must lie within
    :data:`SPI_INCOME_BAND_FUNDING_MASS_TOLERANCE` of the reallocated mass,
    relative to it, as the stage gate held them (microcosm#931). A band's
    ``donor_weight`` is clone 0's, and each clone funds its donors at its own
    mass scale, so the weight times the band's donors is its mass only where
    every clone takes one scale (microcosm#1815).
    """

    banded = 0.0
    for row in band_rows:
        banded += float(row["weighted_taxpayers"])
    funded = 0.0
    for row in funding_rows:
        funded += float(row["donor_mass"])
    allowed = SPI_INCOME_BAND_FUNDING_MASS_TOLERANCE * max(abs(reallocated_mass), 1.0)
    return all(abs(value - reallocated_mass) <= allowed for value in (banded, funded))


def _funding_strata(household: pd.DataFrame) -> pd.Series:
    """Each household's funding stratum label.

    The declared strata joined by ``|``; where the table carries the
    geographic clone index, the household's clone is appended, so every clone
    funds its own donors from its own regions (microcosm#931).
    """

    missing = sorted(set(SPI_INCOME_BAND_FUNDING_STRATA) - set(household.columns))
    if missing:
        raise ValueError(f"SPI income band donor funding needs columns {missing}.")
    columns = [
        household[column].astype(str) for column in SPI_INCOME_BAND_FUNDING_STRATA
    ]
    if _geographic_clone_indices(household) is not None:
        columns.append(household[ladder_clone_index_column("household")].astype(str))
    label = columns[0]
    for column in columns[1:]:
        label = label + "|" + column
    return label.reset_index(drop=True)


def _geographic_clone_indices(household: pd.DataFrame) -> np.ndarray | None:
    """Each household's geographic clone index, or None without the column.

    The clone-first spine's ``geographic_expand`` stage (microcosm#931) gives
    every household the index of its geographic clone in
    ``household_clone_index``, and its copies keep their root's; a household
    table without the column is one clone. Refuses a non-integer column,
    a household without an index and a negative index, each in a fixed
    sentence naming the column (and, for a column that is not integer, its
    dtype): never a count, an id or a value.
    """

    column = ladder_clone_index_column("household")
    if column not in household.columns:
        return None
    values = household[column]
    if pd.api.types.is_bool_dtype(values.dtype) or not (
        pd.api.types.is_integer_dtype(values.dtype)
    ):
        raise ValueError(
            "SPI income band donors seat each geographic clone on an integer "
            f"{column!r} column; it has dtype {values.dtype}."
        )
    if bool(values.isna().any()):
        raise ValueError(
            f"A household row carries no {column!r}; SPI income band donors seat "
            "each geographic clone."
        )
    indices = values.to_numpy(dtype=np.int64)
    if bool((indices < 0).any()):
        raise ValueError(
            f"A household row carries a negative {column!r}; SPI income band "
            "donors seat each geographic clone."
        )
    return indices


def _geographic_clone_count(indices: np.ndarray | None) -> int:
    """``K``, one more than the largest clone index, refused with a gap below it.

    Every clone from 0 to ``K - 1`` must carry a household: each one seats
    the band's seats, so a missing clone would leave its share of the
    published mass unseated. The refusal is a fixed sentence naming the
    column, with no count.
    """

    if indices is None or not indices.size:
        return 1
    clone_count = int(indices.max()) + 1
    if int(np.unique(indices).size) != clone_count:
        raise ValueError(
            f"A {ladder_clone_index_column('household')!r} value from 0 to the "
            "largest is "
            "carried by no household; SPI income band donors seat clones 0 to "
            "K - 1."
        )
    return clone_count


#: Rows tried for the exact-total correction before the stage refuses.
_EXACT_TOTAL_CORRECTION_CANDIDATES = 256


def _exact_incumbent_total(
    values: np.ndarray, *, target: float, incumbent_rows: int
) -> np.ndarray:
    """Weights whose sum is exactly ``target``, corrected on an incumbent row.

    The reallocation conserves mass arithmetically; the float sum can still
    miss the incoming total in its last bits. The correction goes onto one
    incumbent row, never a donor, so the donors keep their equal band weights
    bit for bit. A heavy row moves the sum in coarse steps that can jump over
    the target, so the heaviest rows are tried first and the lightest
    positive rows, whose steps are finer, straight after; the order depends
    only on the weights, so the corrected row is reproducible.
    """

    if float(values.sum()) == target:
        return values
    incumbents = values[:incumbent_rows]
    positive = np.flatnonzero(incumbents > 0.0)
    heaviest_first = positive[np.argsort(-incumbents[positive], kind="stable")]
    half = _EXACT_TOTAL_CORRECTION_CANDIDATES // 2
    candidates = dict.fromkeys(
        int(index) for index in (*heaviest_first[:half], *heaviest_first[::-1][:half])
    )
    for index in candidates:
        corrected = _exact_total_correction(
            values, target=target, correction_index=index
        )
        if corrected is not None:
            return corrected
    raise ValueError(
        "SPI income band donor funding has no representable exact-total correction."
    )


@dataclass(frozen=True)
class UKSPIIncomeBandDonorStageTransform:
    """Whole-stage transform for the reserved SPI income band rows."""

    spi_tab_path: Path
    stage: SourceStageSpec
    seed: int = SPI_INCOME_BAND_DONOR_SEED
    # The survey-side sample fraction of a #627 scale-ladder build. The stage
    # no longer scales its counts by it: the seating and mass scales follow
    # the frame itself. It is carried into the receipt so the gate can require
    # both scales to be one on a full build.
    sample_fraction: float = 1.0
    donor_table: pd.DataFrame | None = field(default=None, repr=False, compare=False)
    band_taxpayers: Mapping[int, float] | None = None
    # The income stage's donor age model; read from the vendored ONS resource
    # and the engine's State Pension age at the build period when not given.
    age_model: SPIDonorAgeModel | None = field(default=None, repr=False, compare=False)
    last_result: UKSPIIncomeBandDonorResult | None = field(default=None, init=False)

    def __init__(
        self,
        spi_tab_path: str | Path,
        *,
        stage: SourceStageSpec,
        seed: int = SPI_INCOME_BAND_DONOR_SEED,
        sample_fraction: float = 1.0,
        donor_table: pd.DataFrame | None = None,
        band_taxpayers: Mapping[int, float] | None = None,
        age_model: SPIDonorAgeModel | None = None,
    ) -> None:
        if donor_table is not None and not isinstance(donor_table, pd.DataFrame):
            raise TypeError("donor_table must be a pandas DataFrame.")
        if age_model is not None and not isinstance(age_model, SPIDonorAgeModel):
            raise TypeError("age_model must be an SPIDonorAgeModel.")
        object.__setattr__(self, "age_model", age_model)
        object.__setattr__(self, "spi_tab_path", Path(spi_tab_path))
        object.__setattr__(self, "stage", stage)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "sample_fraction", float(sample_fraction))
        object.__setattr__(
            self,
            "donor_table",
            None if donor_table is None else donor_table.copy(deep=True),
        )
        object.__setattr__(
            self,
            "band_taxpayers",
            None if band_taxpayers is None else dict(band_taxpayers),
        )
        object.__setattr__(self, "last_result", None)

    def __call__(self, frame: Frame) -> Frame:
        validate_uk_national_frame(frame)
        _assert_band_donor_stage_parameters(self.stage, seed=self.seed)
        if self.donor_table is None:
            identity = verify_spi_donor_identity(self.spi_tab_path)
            raw = read_spi_donor_tape(identity.path)
            if not isinstance(identity, VerifiedSPIDonorIdentity):
                raise TypeError("SPI donor identity verification returned no proof.")
        else:
            raw = self.donor_table.copy(deep=True)
        period = int(uk_time_period(frame))
        propensity = spi_income_band_donor_propensity(
            raw,
            age_model=(
                load_spi_donor_age_model(period)
                if self.age_model is None
                else self.age_model
            ),
        )
        band_taxpayers = (
            load_hmrc_itl_band_taxpayers(period)
            if self.band_taxpayers is None
            else dict(self.band_taxpayers)
        )
        result = stack_spi_income_band_donors(
            frame,
            propensity=propensity,
            band_taxpayers=band_taxpayers,
            seed=self.seed,
            taxpayer_period=period,
            sample_fraction=self.sample_fraction,
        )
        object.__setattr__(self, "last_result", result)
        return result.frame

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return UK_SPI_INCOME_BAND_DONOR_OUTPUT_COLUMNS

    def checkpoint_metadata(self) -> dict[str, object]:
        if self.last_result is None:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {"evidence": self.last_result.evidence()}


def _operation(stage: SourceStageSpec, kind: str) -> SourceOperationSpec:
    matches = [operation for operation in stage.operations if operation.kind == kind]
    if len(matches) != 1:
        raise ValueError(
            f"Stage {stage.stage!r} must declare exactly one {kind!r} operation."
        )
    return matches[0]


def spi_income_band_donor_operation_parameters(
    *, seed: int = SPI_INCOME_BAND_DONOR_SEED
) -> dict[str, dict[str, object]]:
    """The reviewed operation payload the manifests must carry verbatim."""

    return {
        "stack_income_band_donor_households": {
            "taxpayer_count_resource": SPI_INCOME_BAND_TAXPAYER_RESOURCE,
            "taxpayer_count_measure": SPI_INCOME_BAND_TAXPAYER_MEASURE,
            "taxpayer_count_period": SPI_INCOME_BAND_TAXPAYER_PERIOD,
            "band_lower_bounds": list(SPI_INCOME_BAND_DONOR_LOWER_BOUNDS),
            "minimum_donors_per_band": SPI_INCOME_BAND_MINIMUM_DONORS,
            "maximum_donor_weight": SPI_INCOME_BAND_MAXIMUM_DONOR_WEIGHT,
            "count_rule": SPI_INCOME_BAND_DONOR_COUNT_RULE,
            "weight_rule": SPI_INCOME_BAND_DONOR_WEIGHT_RULE,
            "expected_band_count": len(SPI_INCOME_BAND_DONOR_LOWER_BOUNDS),
            "candidate_population": SPI_INCOME_BAND_DONOR_CANDIDATES,
            "candidate_order": "person_id ascending breaks equal draw keys",
            "draw": SPI_INCOME_BAND_DONOR_DRAW,
            "propensity": SPI_INCOME_BAND_DONOR_PROPENSITY,
            "region_share_resource": SPI_INCOME_BAND_REGION_RESOURCE,
            "region_share_period": SPI_INCOME_BAND_REGION_PERIOD,
            "region_share": SPI_INCOME_BAND_REGION_SHARE,
            "sex_age_share": SPI_INCOME_BAND_SEX_AGE_SHARE,
            "tape_preparation": SPI_INCOME_BAND_DONOR_TAPE_PREPARATION,
            "tape_preparation_seed": SPI_INCOME_BAND_DONOR_TAPE_SEED,
            "seed": seed,
            "salt": SPI_INCOME_BAND_DONOR_DRAW_SALT,
            "clone_index": SPI_INCOME_BAND_DONOR_CLONE_INDEX,
            "id_remapping": SPI_INCOME_BAND_DONOR_ID_REMAPPING,
            "flag_column": HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR,
            "band_column": SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN,
            "carrier_column": PERSON_IS_SPI_INCOME_BAND_CARRIER,
            "funding": SPI_INCOME_BAND_DONOR_FUNDING,
            "funding_strata": list(SPI_INCOME_BAND_FUNDING_STRATA),
            "maximum_reallocation_share": SPI_INCOME_BAND_MAXIMUM_REALLOCATION_SHARE,
            "maximum_donor_household_share": (
                SPI_INCOME_BAND_MAXIMUM_DONOR_HOUSEHOLD_SHARE
            ),
            "seating_scale": SPI_INCOME_BAND_DONOR_SEATING_SCALE,
            "mass_scale": SPI_INCOME_BAND_DONOR_MASS_SCALE,
            "never_zero_weight": True,
            "weight_kind_out": WeightKind.IMPORTANCE.value,
            "conservation": "exact_total",
            "declared_factor": 1.0,
            "reason": SPI_INCOME_BAND_DONOR_MASS_CHANGE_REASON,
        }
    }


def _assert_band_donor_stage_parameters(stage: SourceStageSpec, *, seed: int) -> None:
    """Bind the stage manifest to the reviewed constants."""

    if stage.stage != UK_SPI_INCOME_BAND_DONORS_STAGE_NAME:
        raise ValueError(
            f"SPI income band donor transform received stage {stage.stage!r}."
        )
    kinds = tuple(operation.kind for operation in stage.operations)
    if kinds != ("stack_income_band_donor_households",):
        raise ValueError(
            "spi_income_band_donors must declare exactly one "
            f"stack_income_band_donor_households operation, got {kinds}."
        )
    operation = _operation(stage, "stack_income_band_donor_households")
    expected = spi_income_band_donor_operation_parameters(seed=seed)[
        "stack_income_band_donor_households"
    ]
    actual = dict(operation.parameters)
    if actual != expected:
        drifted = sorted(
            key for key in {*actual, *expected} if actual.get(key) != expected.get(key)
        )
        raise ValueError(
            "spi_income_band_donors stack_income_band_donor_households declaration "
            f"drifted from the reviewed mapping on parameter(s) {drifted}."
        )


__all__ = [
    "HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR",
    "PERSON_IS_SPI_INCOME_BAND_CARRIER",
    "SPI_INCOME_BAND_CAPPED_SEATING",
    "SPI_INCOME_BAND_DONOR_CLONE_INDEX",
    "SPI_INCOME_BAND_DONOR_DRAW_SALT",
    "SPI_INCOME_BAND_DONOR_ID_REMAPPING",
    "SPI_INCOME_BAND_DONOR_LOWER_BOUNDS",
    "SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN",
    "SPI_INCOME_BAND_DONOR_MASS_CHANGE_REASON",
    "SPI_INCOME_BAND_DONOR_SEED",
    "SPI_INCOME_BAND_DONOR_TAPE_SEED",
    "SPI_INCOME_BAND_FULL_SEATING",
    "SPI_INCOME_BAND_FUNDING_STRATA",
    "SPI_INCOME_BAND_MAXIMUM_DONOR_HOUSEHOLD_SHARE",
    "SPI_INCOME_BAND_MAXIMUM_DONOR_WEIGHT",
    "SPI_INCOME_BAND_MAXIMUM_REALLOCATION_SHARE",
    "SPI_INCOME_BAND_MINIMUM_DONORS",
    "SPI_INCOME_BAND_REGION_RESOURCE",
    "SPI_INCOME_BAND_TARGET_COLUMNS",
    "UKSPIIncomeBandDonorResult",
    "UKSPIIncomeBandDonorStageTransform",
    "UK_SPI_INCOME_BAND_DONORS_STAGE_NAME",
    "UK_SPI_INCOME_BAND_DONOR_OUTPUT_COLUMNS",
    "income_band_lower_bound",
    "load_hmrc_itl_band_taxpayers",
    "spi_income_band_donor_operation_parameters",
    "spi_income_band_donor_plan",
    "spi_income_band_donor_propensity",
    "spi_income_band_donor_seats",
    "spi_income_band_propensity",
    "spi_income_band_region_shares",
    "spi_income_band_sex_age_shares",
    "stack_spi_income_band_donors",
]
