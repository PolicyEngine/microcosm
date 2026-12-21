"""The main-home purchase probability (microcosm#1521, workstream 6), on
synthetic data.

The properties: both columns are rates in [0, 1], zero for every household
that is no eligible owner (renters, a home below HMRC's floor, no reference
person), and one value per price band, age band and region; an owner in Wales
or Scotland, whom HMRC's tables do not cover, takes a mean of the fitted
owners of its price band; the frame's expected purchases never exceed HMRC's
and meet them where nothing is capped; a household's copies add no support
and move no rate; every count in the report is of distinct source households
and banded, and its weighted figures cover one set of rows, in which no price
band, region or regional receipts cell is carried by one or two of them, so
no two figures differ by such a cell; the checks judge nothing, so no
threshold and no charge schedule changes a column; each clone's rates are
fitted on its own rows at one-clone weights, and each flag is its household's
identity-keyed uniform below its rate; the report leaf after the solve
changes no weight and writes no column, and what its inputs alone can refuse
is refused when the graph is composed; and the release keeps the two rates
only as allowed extra columns.

Every household, value, weight and count here is invented. The published
tables are HMRC's.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.replicate_strata import replicate_strata
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.uk_runtime import purchase_probability as pp
from microcosm.build.uk_runtime import purchase_report_leaf as leaf
from microcosm.build.uk_runtime.ledger_fact_vendoring import vendored_rows
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.build.uk_runtime.property_purchases import (
    HMRC_SDLT_MINIMUM_CONSIDERATION,
    PROPERTY_PURCHASES_RESOURCE,
    load_property_purchase_targets,
)
from microcosm.build.uk_runtime.receipt_counts import (
    UK_BELOW_TEN_BAND,
    UK_DISCLOSURE_FLOOR,
    UK_WITHHELD,
    rounded_count,
)
from microcosm.build.uk_runtime.rowwise_geography import FRS_REGION_TO_COUNTRY
from microcosm.build.uk_runtime.sdlt_main_home_charges import MainHomeChargeSchedule
from microcosm.build.uk_runtime.terminal_gates import (
    UK_ALLOWED_EXTRA_EXPORT_COLUMNS,
    uk_export_surface_gate,
)
from microcosm.frame import MassChangeRecord, WeightKind

_REGIONS = tuple(FRS_REGION_TO_COUNTRY)
_OWNERS = ("OWNED_OUTRIGHT", "OWNED_WITH_MORTGAGE")
_RENTERS = ("RENT_PRIVATELY", "RENT_FROM_COUNCIL", "RENT_FROM_HA")
_BANDS = len(pp.PRICE_BAND_IDS)
_AGES = len(pp.AGE_BAND_IDS)
_STATUSES = {"within", "outside", "measured", "not_evaluated"}
_SETTLED = 1e-9
#: An invented schedule: a nil band, one rate, and a relief up to a maximum.
_SCHEDULE = MainHomeChargeSchedule(
    period=pp.CHARGES_PERIOD,
    first_buyer_thresholds=(0.0, 300_000.0),
    first_buyer_rates=(0.0, 0.04),
    first_buyer_maximum=500_000.0,
    other_buyer_thresholds=(0.0, 100_000.0, 1_000_000.0),
    other_buyer_rates=(0.0, 0.03, 0.08),
)
#: A second invented schedule, for the calibration year: it charges the
#: lowest price band, with a lower relief than the first one's.
_CALIBRATION = MainHomeChargeSchedule(
    period=pp.CHARGES_PERIOD + 1,
    first_buyer_thresholds=(0.0, 200_000.0),
    first_buyer_rates=(0.0, 0.05),
    first_buyer_maximum=400_000.0,
    other_buyer_thresholds=(0.0, 125_000.0, 250_000.0),
    other_buyer_rates=(0.0, 0.02, 0.05),
)
_CALIBRATED = {
    "calibration_charges": _CALIBRATION.charges,
    "calibration_year": _CALIBRATION.period,
}
_SHARE_FIGURES = (
    "with_the_fitted_share",
    "with_no_first_purchase",
    "with_first_purchases_only",
)


def _facts(**changes) -> pp.PurchaserFacts:
    """Invented tables on HMRC's bands, with a withheld regional cell and no
    relief claims for the oldest band, as the published tables have."""

    rng = np.random.default_rng(7)
    regions = len(pp.PURCHASE_REGIONS)
    by_region = rng.uniform(50.0, 500.0, (_BANDS, regions))
    by_region[-1, 0] = np.nan
    receipts = by_region * rng.uniform(1_000.0, 9_000.0, (_BANDS, 1))
    claims_by_age = rng.uniform(10.0, 200.0, _AGES)
    claims_by_age[-1] = np.nan
    claims_by_region = rng.uniform(20.0, 200.0, regions)
    individuals = np.nansum(receipts, axis=1) * 0.9
    # The lowest band's receipts on additional dwellings exceed individuals'
    # receipts, so it has no positive main-home reference, as HMRC's has not.
    additional = np.nansum(receipts, axis=1) * 0.3
    additional[0] = individuals[0] * 1.2
    fields = {
        "purchases_by_age": rng.uniform(40.0, 400.0, (_BANDS, _AGES)),
        "purchases_age_unknown": rng.uniform(5.0, 40.0, _BANDS),
        "transactions_by_region": by_region,
        "transactions_all_regions": np.nansum(by_region, axis=1) * 1.01,
        "receipts_by_region": receipts,
        "receipts_all_regions": np.nansum(receipts, axis=1) * 1.01,
        "individuals_receipts": individuals,
        "additional_dwelling_purchases": rng.uniform(5.0, 60.0, _BANDS),
        "additional_dwelling_receipts": additional,
        "first_claims_by_age": claims_by_age,
        "first_claims_age_unknown": 12.0,
        "first_claims_by_region": claims_by_region,
        "first_claims_all_regions": float(claims_by_region.sum()),
        "digests": {"invented.json": "0" * 64},
    }
    return pp.PurchaserFacts(**{**fields, **changes})


#: The options of the fit alone, and the ones the fit and the report share.
_FIT_OPTIONS = ("minimum_sources", "cap")
_SHARED_OPTIONS = ("columns", "additional_dwellings", "claim_window")


def _purchases(households, ages, weights, sources, facts, **options):
    """The two rates fitted at ``weights`` and their report at the same
    weights, as the stage makes them for one clone: the fit, then the report
    with the fit. Every other option is the report's."""

    shared = {name: options.pop(name) for name in _SHARED_OPTIONS if name in options}
    fit = {name: options.pop(name) for name in _FIT_OPTIONS if name in options}
    rates = pp.main_residence_rates(
        households, ages, weights, sources, facts, **shared, **fit
    )
    report = pp.main_residence_purchase_report(
        households,
        ages,
        weights,
        sources,
        facts,
        rates.probability,
        rates.first_purchase_share,
        rates=rates,
        **shared,
        **options,
    )
    return SimpleNamespace(
        probability=rates.probability,
        first_purchase_share=rates.first_purchase_share,
        report=report,
    )


_VALUES = st.one_of(
    st.sampled_from(
        [
            0.0,
            HMRC_SDLT_MINIMUM_CONSIDERATION - 1.0,
            HMRC_SDLT_MINIMUM_CONSIDERATION,
            *pp.PRICE_BAND_UPPER_BOUNDS,
            *(bound + 0.5 for bound in pp.PRICE_BAND_UPPER_BOUNDS),
            *pp.FIRST_PURCHASE_CLAIM_WINDOW,
        ]
    ),
    st.floats(1.0, 4_000_000.0),
)


#: A few regions and prices, so that several source households share a cell:
#: two SDLT regions (the first is the one the invented Table 5a withholds in
#: the top band) and Wales, and a price in the lowest, the second and the top
#: band.
_FEW_REGIONS = (*pp.PURCHASE_REGIONS[:2], "WALES")
_FEW_VALUES = (150_000.0, 300_000.0, 450_000.0, 2_500_000.0)


@st.composite
def _frames(draw, *, max_rows: int = 60):
    """Invented households from a few source households, so that some rows
    are copies of one: owners and renters, some without a reference person
    and some of no weight. A frame is either spread over every region and
    price or narrow, on a few of each."""

    rows = draw(st.integers(0, max_rows))
    narrow = draw(st.booleans())

    def column(strategy):
        return draw(st.lists(strategy, min_size=rows, max_size=rows))

    households = pd.DataFrame(
        {
            "region": pd.array(
                column(st.sampled_from(_FEW_REGIONS if narrow else _REGIONS)),
                dtype="string",
            ),
            "tenure_type": pd.array(
                column(st.sampled_from(_OWNERS + _OWNERS + _RENTERS)), dtype="string"
            ),
            "main_residence_value": np.array(
                column(st.sampled_from(_FEW_VALUES) if narrow else _VALUES),
                dtype=float,
            ),
            "property_purchased": np.array(column(st.booleans()), dtype=bool),
            "main_residential_property_purchased_is_first_home": np.array(
                column(st.booleans()), dtype=bool
            ),
        }
    )
    ages = np.array(
        column(st.one_of(st.just(np.nan), st.integers(16, 99).map(float))), dtype=float
    )
    weights = np.array(
        column(st.one_of(st.just(0.0), st.floats(0.5, 500.0))), dtype=float
    )
    sources = np.array(column(st.integers(1, 12)), dtype=np.int64)
    return households, ages, weights, sources


def _eligible(
    households: pd.DataFrame, ages: np.ndarray, *, in_sdlt_regions: bool = True
) -> np.ndarray:
    """Owners of a home at or above HMRC's floor with a reference person, in
    England and Northern Ireland or, with ``in_sdlt_regions`` off, outside."""

    return (
        (households["region"].isin(pp.PURCHASE_REGIONS).to_numpy() == in_sdlt_regions)
        & households["tenure_type"].isin(_OWNERS).to_numpy()
        & (households["main_residence_value"].to_numpy() >= 40_000.0)
        & np.isfinite(ages)
    )


def _carriers(sources: np.ndarray, mask: np.ndarray) -> int:
    return len(np.unique(sources[mask]))


def _banded(value: object) -> bool:
    """A count as ``receipt_counts`` writes one: zero, a band, or rounded."""

    if value in (0, UK_WITHHELD, UK_BELOW_TEN_BAND):
        return True
    return isinstance(value, int) and value >= 10 and value % 10 == 0


_MINIMUMS = st.sampled_from([1, 2, 3, pp.MINIMUM_SOURCE_HOUSEHOLDS])


@settings(max_examples=200, deadline=None)
@given(frame=_frames(), minimum=_MINIMUMS, cap=st.sampled_from([1.0, 0.5]))
def test_the_columns_are_rates_of_the_eligible_owners_only(frame, minimum, cap) -> None:
    households, ages, weights, sources = frame
    out = _purchases(
        households, ages, weights, sources, _facts(), minimum_sources=minimum, cap=cap
    )
    probability, share = out.probability, out.first_purchase_share
    assert len(probability) == len(share) == len(households)
    assert np.all(np.isfinite(probability)) and np.all(np.isfinite(share))
    assert np.all((probability >= 0) & (probability <= cap))
    assert np.all((share >= 0) & (share <= 1))
    # ``eligible`` are the owners HMRC's tables cover; ``outside`` the same
    # owners in Wales and Scotland. No other household takes a rate.
    eligible = _eligible(households, ages)
    outside = _eligible(households, ages, in_sdlt_regions=False)
    assert not probability[~(eligible | outside)].any()
    assert not share[~(eligible | outside)].any()

    # An owner outside the SDLT regions takes a mean of the fitted owners of
    # its price band (of its age band there, where one has it): one value per
    # price band and age band, never above the band's largest fitted rate,
    # and nothing where the band has no fitted owner of positive weight.
    band_of = pp.price_band_codes(households["main_residence_value"])
    age_of = pp.age_band_codes(np.where(eligible | outside, ages, 0.0))
    fitted = eligible & (weights > 0)
    for row in np.flatnonzero(outside):
        peers = fitted & (band_of == band_of[row])
        same = outside & (band_of == band_of[row]) & (age_of == age_of[row])
        assert np.ptp(probability[same]) <= 1e-12
        if not peers.any():
            assert probability[row] == 0
        else:
            assert probability[row] <= probability[peers].max() * (1 + 1e-9)
            assert probability[row] >= probability[peers].min() * (1 - 1e-9)

    # One probability per price band, age band and region, and one share per
    # age band and region: no other household detail enters.
    cells = pd.DataFrame(
        {
            "band": pp.price_band_codes(households["main_residence_value"]),
            "age": pp.age_band_codes(np.where(eligible, ages, 0.0)),
            "region": households["region"].astype(str),
            "probability": probability,
            "share": share,
        }
    )[eligible]
    by_cell = cells.groupby(["band", "age", "region"])
    assert (by_cell["probability"].nunique() <= 1).all()
    assert (cells.groupby(["age", "region"])["share"].nunique() <= 1).all()

    # The expected purchases never exceed HMRC's, and meet them where no
    # probability is capped and the raking settled.
    published = _facts().main_home_purchases(pp.ADDITIONAL_DWELLINGS)
    carrying = eligible & (weights > 0)
    expected = np.bincount(
        cells["band"][carrying[eligible]],
        weights=(weights * probability)[carrying],
        minlength=_BANDS,
    )
    capped = out.report["households"]["probability_capped"]
    for index, entry in enumerate(out.report["probability"]["by_price_band"]):
        assert entry["price_band"] == pp.PRICE_BAND_IDS[index]
        assert entry["published_purchases"] == round(float(published[index]))
        if entry["raking_gap"] > _SETTLED:
            continue
        assert expected[index] <= published[index] * (1 + 1e-6)
        held = (carrying & (cells["band"].reindex(households.index) == index)).any()
        assert entry["without_households"] == (not held)
        if held and capped == 0:
            assert expected[index] == pytest.approx(published[index], rel=1e-6)


@settings(max_examples=150, deadline=None)
@given(frame=_frames(), minimum=_MINIMUMS, copies=st.integers(2, 3))
def test_a_copy_of_a_household_adds_no_support_and_moves_no_rate(
    frame, minimum, copies
) -> None:
    households, ages, weights, sources = frame
    facts = _facts()
    out = _purchases(households, ages, weights, sources, facts, minimum_sources=minimum)
    rows = np.repeat(np.arange(len(households)), copies)
    again = _purchases(
        households.iloc[rows].reset_index(drop=True),
        ages[rows],
        weights[rows] / copies,
        sources[rows],
        facts,
        minimum_sources=minimum,
    )
    assert again.report["households"] == out.report["households"]
    fits = [
        *out.report["probability"]["by_price_band"],
        *again.report["probability"]["by_price_band"],
        out.report["first_purchase_share"],
        again.report["first_purchase_share"],
    ]
    for first, second in zip(
        out.report["probability"]["by_price_band"],
        again.report["probability"]["by_price_band"],
        strict=True,
    ):
        assert first["pooled_age_bands"] == second["pooled_age_bands"]
        assert first["pooled_regions"] == second["pooled_regions"]
    if all(fit["raking_gap"] <= _SETTLED for fit in fits):
        assert again.probability == pytest.approx(
            out.probability[rows], rel=1e-6, abs=1e-12
        )
        assert again.first_purchase_share == pytest.approx(
            out.first_purchase_share[rows], rel=1e-6, abs=1e-12
        )


def _reported(sources: np.ndarray, carrying: np.ndarray, *partitions) -> np.ndarray:
    """The report's rows, by hand: a row leaves while one or two source
    households carry its cell in any of ``partitions``, until none does."""

    kept = set(np.flatnonzero(carrying).tolist())
    while True:
        thin: set[int] = set()
        for codes in partitions:
            held: dict[object, set] = {}
            for row in kept:
                held.setdefault(codes[row], set()).add(sources[row])
            thin |= {row for row in kept if len(held[codes[row]]) < UK_DISCLOSURE_FLOOR}
        if not thin:
            mask = np.zeros(len(carrying), dtype=bool)
            mask[sorted(kept)] = True
            return mask
        kept -= thin


def _near(figure: object, exact: float, *, unit: float = 1.0) -> bool:
    """A figure the report rounds to ``unit``."""

    return abs(float(figure) - exact) <= unit / 2 + 1e-6 * max(1.0, abs(exact))


@settings(max_examples=300, deadline=None)
@given(frame=_frames(), minimum=_MINIMUMS)
def test_the_reports_figures_cover_one_set_of_rows_with_no_small_cell(
    frame, minimum
) -> None:
    households, ages, weights, sources = frame
    facts = _facts()
    out = _purchases(
        households,
        ages,
        weights,
        sources,
        facts,
        minimum_sources=minimum,
        charges=_SCHEDULE.charges,
        **_CALIBRATED,
    )
    report = out.report
    assert report["counted_in"] == "distinct_source_households"
    assert report["disclosure_floor"] == UK_DISCLOSURE_FLOOR
    assert report["report_only"] is True
    assert all(_banded(count) for count in report["households"].values())
    assert _banded(report["first_purchase_share"]["households_in_claim_window"])

    # The rows, by hand: the breakdowns are the price band, the region and
    # the regional receipts cell (the region where HMRC states its receipts
    # in a price band with a positive reference; else one cell for the other
    # rows of those bands and one for the bands with no positive reference).
    eligible = _eligible(households, ages)
    carrying = eligible & (weights > 0)
    value = households["main_residence_value"].to_numpy()
    band = pp.price_band_codes(value)
    region = households["region"].astype(str).to_numpy()
    reference = facts.main_home_receipts(pp.ADDITIONAL_DWELLINGS)
    compared = (reference > 0)[band]
    stated = np.array(
        [
            compared[row]
            and name in pp.PURCHASE_REGIONS
            and np.isfinite(
                facts.receipts_by_region[band[row], pp.PURCHASE_REGIONS.index(name)]
            )
            for row, name in enumerate(region)
        ],
        dtype=bool,
    )
    receipts_cell = [
        name if stated[row] else ("unstated" if compared[row] else "not compared")
        for row, name in enumerate(region)
    ]
    reported = _reported(sources, carrying, band.tolist(), region, receipts_cell)
    assert report["households"]["not_reported"] == rounded_count(
        _carriers(sources, carrying & ~reported)
    )

    def carried(mask: np.ndarray) -> int:
        """A cell of the reported rows holds none or three sources or more."""

        count = _carriers(sources, reported & mask)
        assert count == 0 or count >= UK_DISCLOSURE_FLOOR
        return count

    expected = weights * out.probability
    probability = report["probability"]
    published = facts.main_home_purchases(pp.ADDITIONAL_DWELLINGS)
    shown_bands = [index for index in range(_BANDS) if carried(band == index)]
    for index, entry in enumerate(probability["by_price_band"]):
        if index in shown_bands:
            assert _near(
                entry["expected_purchases"], expected[reported & (band == index)].sum()
            )
        elif _carriers(sources, carrying & (band == index)):
            assert entry["expected_purchases"] == UK_WITHHELD
        else:
            assert entry["expected_purchases"] == 0
    assert _near(probability["published_purchases"], published[shown_bands].sum())
    # Table 7's purchases with the additional dwellings stand beside the main
    # home's, band by band and over the same bands.
    with_dwellings = facts.main_home_purchases("included")
    for index, entry in enumerate(probability["by_price_band"]):
        assert entry["published_purchases_with_additional_dwellings"] == round(
            float(with_dwellings[index])
        )
        assert entry["published_purchases"] == round(float(published[index]))
    assert _near(
        probability["published_purchases_with_additional_dwellings"],
        with_dwellings[shown_bands].sum(),
    )
    assert _near(probability["expected_purchases"], expected[reported].sum())
    assert _near(probability["weighted_households"], weights[reported].sum())

    low, high = pp.FIRST_PURCHASE_CLAIM_WINDOW
    in_window = _carriers(sources, reported & (value > low) & (value <= high))
    for name in ("expected_claims", "mean_share_in_claim_window"):
        figure = report["first_purchase_share"][name]
        assert (figure == UK_WITHHELD) == (0 < in_window < UK_DISCLOSURE_FLOOR)

    # The receipts, row by row at the schedule, and the three figures' rows:
    # every reported row for the total, those of the price bands with a
    # positive reference by price band, and of those the rows HMRC states by
    # region. Two figures differ by whole cells, each held by no source
    # household or by three or more.
    first, other = _SCHEDULE.charges(value)
    share = out.first_purchase_share
    receipts = expected * (share * first + (1 - share) * other)
    carried(~compared)
    carried(compared & ~stated)
    by_band = report["checks"]["expected_receipts_by_price_band"]
    assert [cell["cell"] for cell in by_band["cells"]] == [
        pp.PRICE_BAND_IDS[index] for index in shown_bands if reference[index] > 0
    ]
    for cell in by_band["cells"]:
        rows = reported & (band == pp.PRICE_BAND_IDS.index(cell["cell"]))
        assert _near(cell["expected"], receipts[rows].sum(), unit=1000.0)
    assert _near(
        by_band["total_over_cells_shown"]["expected"],
        receipts[reported & compared].sum(),
        unit=1000.0,
    )
    by_region = report["checks"]["expected_receipts_by_region"]
    assert [cell["cell"] for cell in by_region["cells"]] == [
        name for name in pp.PURCHASE_REGIONS if carried(stated & (region == name))
    ]
    for cell in by_region["cells"]:
        rows = reported & stated & (region == cell["cell"])
        assert _near(cell["expected"], receipts[rows].sum(), unit=1000.0)
    assert _near(
        by_region["total_over_cells_shown"]["expected"],
        receipts[reported & stated].sum(),
        unit=1000.0,
    )

    # What the share decides at or below the claim window, at the calibration
    # year's schedule: three sums over the reported rows of the price bands
    # wholly at or below the window. They are given only where no part that
    # tells two of them apart, or tells them from the facts' schedule, is
    # carried by one or two source households.
    check = report["checks"][pp.SHARE_BELOW_WINDOW_CHECK]
    whole = [
        index for index, upper in enumerate(pp.PRICE_BAND_UPPER_BOUNDS) if upper <= low
    ]
    rows = reported & np.isin(band, whole)
    if not rows.any():
        assert check["status"] == "not_evaluated" and check["reason"]
    else:
        due_first, due_other = _CALIBRATION.charges(value)
        firsts = expected * share
        others = expected - firsts
        parts = [
            (expected, due_first),
            (firsts, due_other - due_first),
            (others, due_other - due_first),
            (firsts, due_first - first),
            (others, due_other - other),
        ]
        thin = any(
            0
            < _carriers(sources, rows & (bought > 0) & (np.round(charge, 2) != 0))
            < UK_DISCLOSURE_FLOOR
            for bought, charge in parts
        )
        figures = dict(
            zip(
                _SHARE_FIGURES,
                (
                    firsts * due_first + others * due_other,
                    expected * due_other,
                    expected * due_first,
                ),
                strict=True,
            )
        )
        assert check["status"] == "measured" and check["threshold"] is None
        assert check["calibration_year"] == _CALIBRATION.period
        assert check["price_bands"] == [pp.PRICE_BAND_IDS[index] for index in whole]
        assert _banded(check["households"])
        assert _near(check["expected_purchases"], expected[rows].sum())
        for name, amounts in figures.items():
            if thin:
                assert check[name] == UK_WITHHELD
            else:
                assert _near(check[name], amounts[rows].sum(), unit=1000.0)

    # The flat draw's total is shown only where three or more paid.
    paid = (
        households["property_purchased"].to_numpy()
        & households["region"].isin(pp.PURCHASE_REGIONS).to_numpy()
        & (weights > 0)
        & (
            np.where(
                households["main_residential_property_purchased_is_first_home"],
                first,
                other,
            )
            > 0
        )
    )
    draw = report["checks"]["expected_against_realised_draw"]
    payers = _carriers(sources, paid)
    if payers == 0:
        assert draw["status"] == "not_evaluated"
    else:
        assert draw["status"] == "measured" and draw["threshold"] is None
        assert _near(draw["expected"], receipts[reported].sum(), unit=1000.0)
        assert (draw["realised"] == UK_WITHHELD) == (payers < UK_DISCLOSURE_FLOOR)
        assert (draw["ratio"] == UK_WITHHELD) == (payers < UK_DISCLOSURE_FLOOR)
    # The report is plain data, as its artifact needs.
    assert json.loads(json.dumps(report)) == report


def test_a_frame_with_enough_households_reports_every_one() -> None:
    """The control: where every cell is held by three source households or
    more, no row is set aside, and the tables show their cells."""

    households, people, weights = _fixed_tables()
    report = leaf.household_purchase_report(
        households, people, weights, _facts(), charge_schedule=_SCHEDULE
    )
    assert report["households"]["not_reported"] == 0
    assert report["households"]["eligible"] == 10
    shown = [
        entry["price_band"]
        for entry in report["probability"]["by_price_band"]
        if entry["expected_purchases"] not in (0, UK_WITHHELD)
    ]
    assert shown == list(pp.PRICE_BAND_IDS[:3])
    by_band = report["checks"]["expected_receipts_by_price_band"]
    # The lowest band has no positive reference, so it is not compared.
    assert [cell["cell"] for cell in by_band["cells"]] == list(pp.PRICE_BAND_IDS[1:3])
    by_region = report["checks"]["expected_receipts_by_region"]
    assert {cell["cell"] for cell in by_region["cells"]} == {"LONDON", "NORTH_WEST"}
    assert (
        by_region["total_over_cells_shown"]["expected"]
        == by_band["total_over_cells_shown"]["expected"]
    )


@settings(max_examples=100, deadline=None)
@given(
    frame=_frames(),
    minimum=_MINIMUMS,
    gap=st.one_of(st.none(), st.floats(0.0, 2.0)),
)
def test_the_checks_judge_nothing(frame, minimum, gap) -> None:
    """No threshold and no charge schedule changes a column, and every check
    ends in a status: none raises."""

    households, ages, weights, sources = frame
    facts = _facts()
    plain = _purchases(
        households, ages, weights, sources, facts, minimum_sources=minimum
    )
    judged = _purchases(
        households,
        ages,
        weights,
        sources,
        facts,
        minimum_sources=minimum,
        charges=_SCHEDULE.charges,
        **_CALIBRATED,
        thresholds=pp.PurchaseCheckThresholds(gap, gap, gap, gap),
    )
    assert np.array_equal(judged.probability, plain.probability)
    assert np.array_equal(judged.first_purchase_share, plain.first_purchase_share)
    receipts = (
        "expected_receipts_by_price_band",
        "expected_receipts_by_region",
        "expected_against_realised_draw",
        pp.SHARE_BELOW_WINDOW_CHECK,
    )
    assert set(plain.report["checks"]) == set(judged.report["checks"])
    assert set(receipts) < set(plain.report["checks"])
    for name in receipts:
        assert plain.report["checks"][name]["status"] == "not_evaluated"
    for check in judged.report["checks"].values():
        assert check["status"] in _STATUSES
        if gap is None:
            assert check["status"] in {"measured", "not_evaluated"}


@settings(max_examples=100, deadline=None)
@given(frame=_frames(), minimum=_MINIMUMS)
def test_the_share_alone_moves_the_charge_below_the_window_between_its_bounds(
    frame, minimum
) -> None:
    """At or below the claim window the report gives the expected SDLT at the
    calibration year's schedule three times. Where the relief never raises a
    charge, the fitted share's figure lies between the two others, and it is
    the one of no first purchase at a share of 0 and the one of first
    purchases only at a share of 1."""

    households, ages, weights, sources = frame
    facts = _facts()
    out = _purchases(households, ages, weights, sources, facts, minimum_sources=minimum)

    def check(share: np.ndarray) -> dict:
        return pp.main_residence_purchase_report(
            households,
            ages,
            weights,
            sources,
            facts,
            out.probability,
            share,
            charges=_SCHEDULE.charges,
            **_CALIBRATED,
        )["checks"][pp.SHARE_BELOW_WINDOW_CHECK]

    fitted, none, every = (
        check(share)
        for share in (
            out.first_purchase_share,
            np.zeros(len(weights)),
            np.ones(len(weights)),
        )
    )
    assert {fitted["status"], none["status"], every["status"]} <= {
        "measured",
        "not_evaluated",
    }
    assert fitted["status"] == none["status"] == every["status"]
    if fitted["status"] == "not_evaluated":
        return
    for one in (fitted, none, every):
        shown = [one[name] != UK_WITHHELD for name in _SHARE_FIGURES]
        assert all(shown) or not any(shown)
    if fitted["with_the_fitted_share"] != UK_WITHHELD:
        assert (
            fitted["with_first_purchases_only"]
            <= fitted["with_the_fitted_share"]
            <= fitted["with_no_first_purchase"]
        )
    if none["with_the_fitted_share"] != UK_WITHHELD:
        assert none["with_the_fitted_share"] == none["with_no_first_purchase"]
    if every["with_the_fitted_share"] != UK_WITHHELD:
        assert every["with_the_fitted_share"] == every["with_first_purchases_only"]


def test_the_calibration_year_and_its_charges_go_together() -> None:
    households, people, weights = _fixed_tables()
    plain = leaf.household_purchase_report(households, people, weights, _facts())[
        "checks"
    ][pp.SHARE_BELOW_WINDOW_CHECK]
    assert plain["status"] == "not_evaluated" and plain["reason"]
    ages = np.full(len(households), 40.0)
    sources = np.arange(len(households))
    probability = np.zeros(len(households))
    for options, message in (
        ({"calibration_year": _CALIBRATION.period}, "go together"),
        ({"calibration_charges": _CALIBRATION.charges}, "go together"),
        ({**_CALIBRATED, "calibration_year": "2031"}, "must be a year"),
    ):
        with pytest.raises(ValueError, match=message):
            pp.main_residence_purchase_report(
                households,
                ages,
                weights,
                sources,
                _facts(),
                probability,
                probability,
                **options,
            )


@settings(max_examples=100, deadline=None)
@given(frame=_frames(), minimum=_MINIMUMS)
def test_keeping_the_additional_dwellings_lowers_no_probability(frame, minimum) -> None:
    households, ages, weights, sources = frame
    facts = _facts()
    excluded, included = (
        _purchases(
            households,
            ages,
            weights,
            sources,
            facts,
            minimum_sources=minimum,
            additional_dwellings=mode,
        )
        for mode in ("excluded", "included")
    )
    settled = all(
        entry["raking_gap"] <= _SETTLED
        for out in (excluded, included)
        for entry in out.report["probability"]["by_price_band"]
    )
    if settled:
        assert np.all(included.probability >= excluded.probability * (1 - 1e-9))


def test_the_bands_are_hmrcs() -> None:
    bounds = pp.PRICE_BAND_UPPER_BOUNDS
    assert len(bounds) == _BANDS - 1 and list(bounds) == sorted(bounds)
    # A price at a bound is in the band the bound closes.
    assert pp.price_band_codes(np.array(bounds)).tolist() == list(range(_BANDS - 1))
    assert pp.price_band_codes(np.array(bounds) + 0.01).tolist() == list(
        range(1, _BANDS)
    )
    lows = [low for _, low in pp.AGE_BANDS]
    assert lows[0] == 0 and lows == sorted(lows)
    assert pp.age_band_codes(np.array(lows)).tolist() == list(range(_AGES))
    assert pp.age_band_codes(np.array(lows[1:]) - 1).tolist() == list(range(_AGES - 1))
    assert pp.age_band_codes(np.array([120.0])).tolist() == [_AGES - 1]


@settings(max_examples=150, deadline=None)
@given(
    people=st.lists(
        st.tuples(st.integers(1, 6), st.integers(0, 99), st.booleans()),
        min_size=0,
        max_size=25,
    )
)
def test_the_reference_person_gives_the_households_age(people) -> None:
    """The flagged person's age; the oldest flagged where several are; the
    oldest person where none is; no age for a household with no person."""

    households = np.arange(1, 8)
    table = pd.DataFrame(people, columns=["household", "age", "head"])
    ages = pp.reference_person_ages(
        households, table["household"], table["age"], table["head"]
    )
    for household, age in zip(households, ages, strict=True):
        members = table[table["household"] == household]
        if members.empty:
            assert np.isnan(age)
            continue
        heads = members[members["head"]]
        assert age == (heads if len(heads) else members)["age"].max()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"weights": np.array([1.0, -1.0, 1.0])}, "Household weights"),
        ({"weights": np.array([1.0, 1.0])}, "do not align"),
        ({"sources": np.array([1.0, np.nan, 2.0])}, "no source household"),
        ({"cap": 0.0}, "cap"),
        ({"cap": 1.5}, "cap"),
        ({"claim_window": (625_000.0, 250_000.0)}, "claim window"),
        ({"additional_dwellings": "some"}, "additional_dwellings"),
        ({"region": "ATLANTIS"}, "unknown FRS regions"),
    ],
)
def test_bad_inputs_are_refused(change, message) -> None:
    households = pd.DataFrame(
        {
            "region": [change.get("region", "LONDON"), "LONDON", "WALES"],
            "tenure_type": ["OWNED_OUTRIGHT"] * 3,
            "main_residence_value": [300_000.0, 500_000.0, 200_000.0],
        }
    )
    arguments = {
        "weights": np.ones(3),
        "sources": np.arange(3),
        **{name: value for name, value in change.items() if name != "region"},
    }
    with pytest.raises(ValueError, match=message):
        _purchases(
            households,
            np.array([40.0, 50.0, 60.0]),
            arguments.pop("weights"),
            arguments.pop("sources"),
            _facts(),
            **arguments,
        )


# ----------------------------------------------------------------------------
# HMRC's tables


def test_the_packaged_facts_are_the_vendored_tables() -> None:
    facts = pp.load_purchaser_facts()
    assert set(facts.digests) == {
        pp.PURCHASER_FACTS_RESOURCE,
        PROPERTY_PURCHASES_RESOURCE,
    }
    # The additional dwellings are the property purchases stage's own
    # allocation to households, band by band.
    stage = load_property_purchase_targets().additional_residential
    assert stage.band_ids == pp.PRICE_BAND_IDS
    assert facts.additional_dwelling_purchases == pytest.approx(stage.band_transactions)
    main = facts.main_home_purchases("excluded")
    kept = facts.main_home_purchases("included")
    assert np.all(main > 0) and np.all(main < kept)
    assert kept - main == pytest.approx(stage.band_transactions)
    # Table 7 states every age band's purchases in every price band; Table 5a
    # withholds only small regional cells, so the regions' stated shares
    # leave little of each band.
    assert not np.isnan(facts.purchases_by_age).any()
    stated = np.nansum(facts.transactions_by_region, axis=1)
    assert stated / facts.transactions_all_regions == pytest.approx(1.0, abs=0.03)
    # The receipts on additional dwellings are part of individuals' receipts
    # above the nil-rate band, where a main home pays.
    assert np.all(facts.additional_dwelling_receipts > 0)
    assert np.all(facts.main_home_receipts("excluded")[1:] > 0)
    assert facts.main_home_receipts("included") == pytest.approx(
        facts.individuals_receipts
    )
    # The relief's claims by region add up to the published total, and its
    # claims by age leave only the claims of unknown age.
    assert np.nansum(facts.first_claims_by_region) == pytest.approx(
        facts.first_claims_all_regions, rel=0.01
    )
    assert np.nansum(
        facts.first_claims_by_age
    ) + facts.first_claims_age_unknown == pytest.approx(
        facts.first_claims_all_regions, rel=0.01
    )


def _packaged_rows() -> tuple[list, list]:
    return (
        list(
            vendored_rows(
                pp.PURCHASER_FACTS_RESOURCE, fiscal_start=pp.FACTS_FISCAL_START
            )
        ),
        list(vendored_rows(PROPERTY_PURCHASES_RESOURCE)),
    )


def test_the_facts_reader_refuses_a_repeated_or_missing_cell() -> None:
    purchaser, stamp = _packaged_rows()
    by_age = next(
        row
        for row in purchaser
        if "table_7" in row["layout"]["record_set_id"]
        and row["layout"]["groupby_value_id"] in pp.PRICE_BAND_IDS
    )
    with pytest.raises(ValueError, match="repeat the cell"):
        pp.purchaser_facts_from_rows([*purchaser, by_age], stamp)
    without_totals = [
        row
        for row in purchaser
        if not (
            "table_5a" in row["layout"]["record_set_id"]
            and row["geography"]["id"] == "hmrc:england_and_northern_ireland"
        )
    ]
    with pytest.raises(ValueError, match="all-regions"):
        pp.purchaser_facts_from_rows(without_totals, stamp)
    without_claims = [
        row for row in purchaser if "table_9a" not in row["layout"]["record_set_id"]
    ]
    with pytest.raises(ValueError, match="relief claims"):
        pp.purchaser_facts_from_rows(without_claims, stamp)


def test_facts_that_leave_a_band_without_purchases_are_refused() -> None:
    facts = _facts()
    emptied = replace(
        facts,
        additional_dwelling_purchases=np.nansum(facts.purchases_by_age, axis=1) + 1e6,
    )
    with pytest.raises(ValueError, match="no main-home purchases"):
        emptied.main_home_purchases("excluded")
    assert np.all(emptied.main_home_purchases("included") > 0)
    with pytest.raises(ValueError, match="shape"):
        _facts(purchases_age_unknown=np.ones(_BANDS + 1))
    with pytest.raises(ValueError, match="nonnegative"):
        _facts(first_claims_by_region=-np.ones(len(pp.PURCHASE_REGIONS)))


# ----------------------------------------------------------------------------
# The charge schedule


@settings(max_examples=200, deadline=None)
@given(prices=st.lists(st.floats(0.0, 5_000_000.0), min_size=1, max_size=20))
def test_the_schedule_charges_each_slice_at_its_rate(prices) -> None:
    prices = np.sort(np.array(prices))
    first, other = _SCHEDULE.charges(prices)
    # 3% between GBP 100,000 and GBP 1m, 8% above.
    by_hand = 0.03 * np.clip(prices - 100_000.0, 0.0, 900_000.0) + 0.08 * np.clip(
        prices - 1_000_000.0, 0.0, None
    )
    assert other == pytest.approx(by_hand)
    assert np.all(np.diff(other) >= -1e-9)
    relieved = prices <= _SCHEDULE.first_buyer_maximum
    assert first[~relieved] == pytest.approx(other[~relieved])
    assert first[relieved] == pytest.approx(
        0.04 * np.clip(prices[relieved] - 300_000.0, 0.0, None)
    )


@pytest.mark.parametrize(
    "change",
    [
        {"period": 2024.0},
        {"first_buyer_thresholds": (0.0, 100.0, 50.0)},
        {"other_buyer_thresholds": (10.0, 100.0, 200.0)},
        {"other_buyer_rates": (0.0, 0.1)},
        {"first_buyer_rates": (0.0, -0.1)},
        {"first_buyer_maximum": 0.0},
    ],
)
def test_a_malformed_schedule_is_refused(change) -> None:
    with pytest.raises(ValueError):
        replace(_SCHEDULE, **change)


# ----------------------------------------------------------------------------
# The draw in the property purchases stage


def _uniforms(ids: np.ndarray, salt: str) -> np.ndarray:
    return stable_identity_uniforms(ids, seed=pp.DRAW_SEED, salt=salt)


@settings(max_examples=100, deadline=None)
@given(frame=_frames(), clones=st.integers(1, 3), data=st.data())
def test_each_clone_is_fitted_on_its_own_and_each_flag_is_drawn_below_its_rate(
    frame, clones, data
) -> None:
    households, ages, weights, sources = frame
    rows = len(households)
    ids = np.arange(1, rows + 1, dtype=np.int64) * 7
    labels = np.array(
        data.draw(st.lists(st.integers(0, clones - 1), min_size=rows, max_size=rows)),
        dtype=np.int64,
    )
    strata = replicate_strata(labels, rows=rows, replicates=clones)
    facts = _facts()
    drawn = pp.draw_main_residence_purchases(
        households, ages, weights, sources, ids, strata, facts
    )

    # Each clone's rates are those of a frame of that clone alone, at the
    # clone count times its weights: no other clone's row moves them.
    for stratum in strata:
        alone = pp.main_residence_rates(
            households.iloc[stratum.rows],
            ages[stratum.rows],
            weights[stratum.rows] * clones,
            sources[stratum.rows],
            facts,
        )
        assert np.array_equal(drawn.probability[stratum.rows], alone.probability)
        assert np.array_equal(
            drawn.first_purchase_share[stratum.rows], alone.first_purchase_share
        )

    # Each flag is the household's own uniform, on the stream of the flat
    # draw it replaces, below the household's own rate.
    assert drawn.purchased.dtype == drawn.first_home.dtype == bool
    assert np.array_equal(
        drawn.purchased, _uniforms(ids, "property_purchased") < drawn.probability
    )
    assert np.array_equal(
        drawn.first_home,
        _uniforms(ids, "main_residential_property_purchased_is_first_home")
        < drawn.first_purchase_share,
    )
    # So a household of no probability never buys and one of probability 1
    # always does.
    assert not drawn.purchased[drawn.probability == 0].any()
    assert drawn.purchased[drawn.probability == 1].all()
    assert list(drawn.columns()) == [
        pp.PROBABILITY_COLUMN,
        pp.FIRST_PURCHASE_SHARE_COLUMN,
        pp.PURCHASED_COLUMN,
        pp.FIRST_HOME_COLUMN,
    ]

    # The receipt is clone 0's report at one-clone weights, with the fit and
    # the flags it drew; more than one clone adds the clones' block.
    receipt = drawn.receipt
    assert receipt["report_only"] is True and receipt["weights"] == "the_fit's"
    assert {check["status"] for check in receipt["checks"].values()} <= _STATUSES
    assert set(receipt["draws"]) == {pp.PURCHASED_COLUMN, pp.FIRST_HOME_COLUMN}
    assert ("clones" in receipt) == (clones > 1)
    first = strata[0]
    assert first.replicate == 0
    alone = pp.draw_main_residence_purchases(
        households.iloc[first.rows],
        ages[first.rows],
        weights[first.rows] * clones,
        sources[first.rows],
        ids[first.rows],
        replicate_strata(None, rows=len(first.rows)),
        facts,
    )
    assert {k: v for k, v in receipt.items() if k != "clones"} == alone.receipt
    json.dumps(receipt)


def test_the_draw_refuses_a_repeated_id_and_arrays_out_of_line() -> None:
    households, people, weights = _fixed_tables()
    ages = np.full(len(households), 40.0)
    sources = households["source_household_id"].to_numpy()
    ids = households["household_id"].to_numpy()
    strata = replicate_strata(None, rows=len(households))
    with pytest.raises(ValueError, match="id repeats"):
        pp.draw_main_residence_purchases(
            households, ages, weights, sources, np.ones_like(ids), strata, _facts()
        )
    with pytest.raises(ValueError, match="do not align"):
        pp.draw_main_residence_purchases(
            households, ages[:-1], weights, sources, ids, strata, _facts()
        )


def test_the_manifest_s_main_residence_block_is_the_module_s_constants() -> None:
    """The stage's manifest carries the block verbatim (the stage refuses a
    drift), so the block must state the constants the rule runs on."""

    block = pp.main_residence_operation_parameters()
    assert block["method"] == pp.METHOD_VERSION
    assert block["minimum_source_households"] == pp.MINIMUM_SOURCE_HOUSEHOLDS
    assert block["probability_cap"] == pp.PROBABILITY_CAP
    assert block["first_purchase_claim_window"] == list(pp.FIRST_PURCHASE_CLAIM_WINDOW)
    assert block["outside_fit_regions"] == pp.OUTSIDE_SDLT_REGIONS
    assert block["additional_dwellings"] == pp.ADDITIONAL_DWELLINGS
    assert block["draws"] == {
        pp.PURCHASED_COLUMN: {
            "below": pp.PROBABILITY_COLUMN,
            "salt": pp.PURCHASED_COLUMN,
            "seed": pp.DRAW_SEED,
        },
        pp.FIRST_HOME_COLUMN: {
            "below": pp.FIRST_PURCHASE_SHARE_COLUMN,
            "salt": pp.FIRST_HOME_COLUMN,
            "seed": pp.DRAW_SEED,
        },
    }
    assert set(block["outputs"]) == set(block["draws"]) | {
        pp.PROBABILITY_COLUMN,
        pp.FIRST_PURCHASE_SHARE_COLUMN,
    }


# ----------------------------------------------------------------------------
# The report leaf in a graph


def _fixed_tables() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Owners in two regions and three price bands, each cell held by three
    source households or more, with a renter, a Welsh owner, a copy of one
    household and a household whose two flagged people differ in age. The
    households carry the two rates and the two flags, as the property
    purchases stage writes them at the spine's weights; the weights returned
    are other ones, the solved weights."""

    rows = []
    for source in range(1, 13):
        rows.append(
            {
                "source": source,
                "region": "LONDON" if source % 2 else "NORTH_WEST",
                "tenure": _OWNERS[source % 2],
                "value": (180_000.0, 420_000.0, 800_000.0)[source % 3],
                "age": 24 + 5 * source,
            }
        )
    rows.append({**rows[0]})
    rows.append({**rows[1], "source": 21, "tenure": "RENT_PRIVATELY"})
    rows.append({**rows[2], "source": 22, "region": "WALES"})
    ids = np.arange(1, len(rows) + 1, dtype=np.int64)
    households = pd.DataFrame(
        {
            "household_id": ids,
            "source_household_id": np.array([row["source"] for row in rows]),
            "region": pd.array([row["region"] for row in rows], dtype="string"),
            "tenure_type": pd.array([row["tenure"] for row in rows], dtype="string"),
            "main_residence_value": np.array([row["value"] for row in rows]),
        }
    )
    drawn = pp.draw_main_residence_purchases(
        households,
        np.array([row["age"] for row in rows], dtype=float),
        np.linspace(100.0, 200.0, len(rows)),
        households["source_household_id"].to_numpy(),
        ids,
        replicate_strata(None, rows=len(rows)),
        _facts(),
    )
    for column, values in drawn.columns().items():
        households[column] = values
    # Two people in each household: the reference person and a younger one.
    people = pd.DataFrame(
        {
            "person_id": np.arange(1, 2 * len(rows) + 1, dtype=np.int64),
            "person_household_id": np.repeat(ids, 2),
            "person_benunit_id": np.repeat(ids, 2),
            "age": np.array(
                [age for row in rows for age in (row["age"], 5)], dtype=np.int64
            ),
            "is_household_head": np.tile([True, False], len(rows)),
        }
    )
    return households, people, np.linspace(80.0, 220.0, len(rows))


def _frame(households: pd.DataFrame, people: pd.DataFrame, weights: np.ndarray):
    return uk_national_frame(
        person=people,
        benunit=pd.DataFrame({"benunit_id": households["household_id"].to_numpy()}),
        household=households,
        time_period="2024",
        weight_kind=WeightKind.CALIBRATED,
        household_weights=weights,
        mass_log=(
            MassChangeRecord(
                "household", float(weights.sum()), float(weights.sum()), 1.0, "solve"
            ),
        ),
    )


_IDENTIFIERS = {
    "person_id",
    "benunit_id",
    "household_id",
    "person_household_id",
    "person_benunit_id",
}


def _root_graph(frame, *, drop: tuple[str, str] | None = None, dtypes=None):
    from microcosm.graph import (
        Capabilities,
        Determinism,
        Graph,
        KernelBase,
        KernelResult,
        Node,
        Owned,
        SourceRef,
        StructuralDelta,
    )

    class Create(KernelBase):
        ref = "fixture.create@1"
        capabilities = Capabilities(
            Determinism.DETERMINISTIC, structural=StructuralDelta.CREATE
        )

        def run(self, context):
            return KernelResult(frame=frame)

    outputs = tuple(
        Owned(
            entity,
            column,
            (dtypes or {}).get((entity, column), str(table[column].dtype)),
        )
        for entity in frame.entities
        for table in (frame.table(entity),)
        for column in table.columns
        if column not in _IDENTIFIERS and (entity, column) != drop
    )
    graph = Graph(
        "uk",
        (SourceRef("fixture", "raw-bytes-v1"),),
        (
            Node(
                id="root",
                kernel=Create.ref,
                structural=StructuralDelta.CREATE,
                sources=("fixture",),
                outputs=outputs,
            ),
        ),
    )
    return graph, Create()


def _fixed_root(**options):
    households, people, weights = _fixed_tables()
    return _root_graph(_frame(households, people, weights), **options)


def test_the_leaf_changes_no_weight_and_no_column_and_writes_its_report(
    tmp_path,
) -> None:
    from microcosm.build.uk_runtime import full_build_cli
    from microcosm.build.uk_runtime.graph_population import population_slices
    from microcosm.graph import (
        ContentStore,
        KernelRegistry,
        Node,
        StructuralDelta,
        compile_graph,
        run_graph,
    )

    households, people, weights = _fixed_tables()
    frame = _frame(households, people, weights)
    facts = _facts()
    root, create = _root_graph(frame)
    # A reader appended before the leaf, as the calibrated gates are: the
    # sub-graph through it, which the build runs for the solve, has no leaf.
    reader = Node(
        id="reader",
        kernel="fixture.reader@1",
        population="root",
        inputs=population_slices(
            {(o.entity, o.column): o.dtype for o in root.nodes[0].outputs}
        ),
    )
    with_reader = leaf.add_uk_purchase_report_leaf(
        replace(root, nodes=(*root.nodes, reader)), population="root", facts=facts
    )
    assert leaf.NODE_ID in {node.id for node in with_reader.nodes}
    assert leaf.NODE_ID not in {
        node.id for node in full_build_cli._through(with_reader, "reader").nodes
    }

    graph = leaf.add_uk_purchase_report_leaf(
        root,
        population="root",
        facts=facts,
        engine_identity="an-engine",
        calibration_year=_CALIBRATION.period,
    )
    node = graph.node(leaf.NODE_ID)
    assert node.structural is StructuralDelta.NONE
    assert node.weights is None
    assert node.outputs == ()
    registry = KernelRegistry()
    registry.register(create)
    schedules = {schedule.period: schedule for schedule in (_SCHEDULE, _CALIBRATION)}
    leaf.register_uk_purchase_report_kernel(
        registry, facts=lambda: facts, charge_schedule=schedules.__getitem__
    )
    source = tmp_path / "fixture.txt"
    source.write_text("main-home purchase report fixture")
    store = ContentStore(tmp_path / "store")
    manifest = run_graph(
        compile_graph(graph), sources={"fixture": source}, store=store, kernels=registry
    )
    after = manifest.population("root")
    assert np.array_equal(after.weights_for("household").values, weights)
    for entity in frame.entities:
        pd.testing.assert_frame_equal(
            after.table(entity).reset_index(drop=True),
            frame.table(entity).reset_index(drop=True),
        )

    expected = leaf.household_purchase_report(
        households,
        people,
        weights,
        facts,
        charge_schedule=_SCHEDULE,
        calibration_charge_schedule=_CALIBRATION,
    )
    out = tmp_path / "out"
    full_build_cli._materialize_evidence(manifest, store, out)
    report = json.loads((out / f"{leaf.NODE_ID}.report.json").read_text())
    assert report == json.loads(json.dumps(expected))
    assert report["kind"] == "uk_main_residence_purchase_report"
    assert report["weights"] == leaf.SOLVED_WEIGHTS
    assert report["report_only"] is True
    assert report["parameters"]["charge_schedule"] == _SCHEDULE.payload()
    assert report["parameters"]["calibration_charge_schedule"] == (
        _CALIBRATION.payload()
    )
    checks = report["checks"]
    assert {check["status"] for check in checks.values()} <= _STATUSES
    # The fixed tables hold the lowest price band, which the second schedule
    # charges, so the share's check is measured at the calibration year.
    assert checks[pp.SHARE_BELOW_WINDOW_CHECK]["status"] == "measured"
    assert checks[pp.SHARE_BELOW_WINDOW_CHECK]["calibration_year"] == (
        _CALIBRATION.period
    )
    # At the solved weights the purchases no longer hold by construction:
    # the price band totals are held to the drift threshold, and the age and
    # region cells are measured.
    assert checks["purchases_by_price_band"]["threshold"] == (
        pp.CHECK_THRESHOLDS.drift_gap
    )
    assert checks["purchases_by_price_band_and_age"]["threshold"] is None
    assert checks["purchases_by_price_band_and_region"]["threshold"] is None
    assert checks["expected_against_realised_draw"]["status"] in _STATUSES
    assert not list(out.glob(f"{leaf.NODE_ID}.sidecar*"))


def _context(node, households, people, weights):
    return SimpleNamespace(
        params=node.params,
        tables={"household": households, "person": people},
        weights={"household": SimpleNamespace(values=weights)},
    )


def test_the_node_binds_the_facts_and_the_engine_and_the_kernel_refuses_other_facts() -> (
    None
):
    root, _ = _fixed_root()
    facts = _facts()

    def node(**options):
        return leaf.add_uk_purchase_report_leaf(
            root, population="root", **{"facts": facts, **options}
        ).node(leaf.NODE_ID)

    plain = node()
    assert plain.params["engine_identity"] is None
    assert plain.params["charges_period"] is None
    assert plain.params["drift_gap"] == pp.CHECK_THRESHOLDS.drift_gap
    moved = replace(facts, digests={"invented.json": "1" * 64})
    assert node(facts=moved).params != plain.params
    assert node(engine_identity="an-engine").params != plain.params
    assert node(engine_identity="an-engine").params["charges_period"] == (
        pp.CHARGES_PERIOD
    )
    # The calibration year is bound with the engine, and it re-keys the leaf.
    assert plain.params["calibration_year"] is None
    assert node(calibration_year=2031).params["calibration_year"] is None
    bound = node(engine_identity="an-engine", calibration_year=2031).params
    assert bound["calibration_year"] == 2031
    assert bound != node(engine_identity="an-engine").params
    with pytest.raises(ValueError, match="must be a year"):
        node(calibration_year="2031")
    assert (
        node(thresholds=pp.PurchaseCheckThresholds(None, None, None, None)).params
        != plain.params
    )
    households, people, weights = _fixed_tables()
    kernel = leaf.UKPurchaseReportKernel(lambda: moved)
    with pytest.raises(ValueError, match="differ from the ones"):
        kernel.run(_context(plain, households, people, weights))
    with pytest.raises(ValueError, match="no digest"):
        node(facts=replace(facts, digests={}))


@pytest.mark.parametrize(
    "failure",
    [ImportError("no engine here"), ValueError("no schedule"), "another year"],
)
def test_a_missing_charge_schedule_never_fails_the_leaf(failure) -> None:
    """The schedule feeds report-only checks. An engine that gives none, or
    one for another year, leaves the receipts checks not evaluated, and the
    report says why."""

    root, _ = _fixed_root()
    facts = _facts()
    node = leaf.add_uk_purchase_report_leaf(
        root,
        population="root",
        facts=facts,
        engine_identity="an-engine",
        calibration_year=_CALIBRATION.period,
    ).node(leaf.NODE_ID)
    households, people, weights = _fixed_tables()

    def schedule(period):
        if isinstance(failure, Exception):
            raise failure
        return replace(_SCHEDULE, period=period + 1)

    result = leaf.UKPurchaseReportKernel(lambda: facts, schedule).run(
        _context(node, households, people, weights)
    )
    assert result.columns == {}
    report = json.loads(result.artifacts["report"])
    assert report["parameters"]["charge_schedule"] is None
    assert report["parameters"]["charge_schedule_unavailable"]
    assert report["parameters"]["calibration_charge_schedule"] is None
    assert report["parameters"]["calibration_charge_schedule_unavailable"]
    assert report["checks"]["expected_receipts_by_region"]["status"] == "not_evaluated"
    assert report["checks"][pp.SHARE_BELOW_WINDOW_CHECK]["status"] == "not_evaluated"
    assert report["checks"]["purchases_by_price_band"]["status"] in _STATUSES
    assert result.receipt["report_only"] is True
    assert set(result.receipt["checks"].values()) <= _STATUSES


_NEEDED = [
    (entity, name)
    for entity, names in leaf.purchase_report_input_columns().items()
    for name in names
]


def test_the_leaf_reads_the_columns_the_report_names() -> None:
    columns = pp.DEFAULT_COLUMNS
    needed = leaf.purchase_report_input_columns(columns)
    assert set(needed["household"]) == {
        columns.region,
        columns.tenure,
        columns.value,
        "source_household_id",
        pp.PROBABILITY_COLUMN,
        pp.FIRST_PURCHASE_SHARE_COLUMN,
        columns.purchased,
        columns.first_home,
    }
    assert set(needed["person"]) == {columns.age, columns.reference_person}
    root, _ = _fixed_root()
    household, person = (
        leaf.add_uk_purchase_report_leaf(root, population="root", facts=_facts())
        .node(leaf.NODE_ID)
        .inputs
    )
    assert (household.entity, person.entity) == ("household", "person")
    assert set(household.columns) == set(needed["household"])
    assert set(person.columns) == set(needed["person"])


@pytest.mark.parametrize("missing", _NEEDED)
def test_a_population_without_a_column_the_leaf_reads_builds_only_with_a_leave(
    missing,
) -> None:
    """Every column the leaf reads decides it: without one the graph is
    refused when it is composed, and only the leave skips the leaf. A
    population that carries them all composes the leaf either way."""

    root, _ = _fixed_root(drop=missing)
    columns = {(o.entity, o.column): o.dtype for o in root.nodes[0].outputs}
    assert not leaf.uk_purchase_report_applies(columns)
    with pytest.raises(ValueError, match=f"{missing[0]}.{missing[1]}") as refusal:
        leaf.add_uk_purchase_report_leaf(root, population="root", facts=_facts())
    assert "--allow-no-household-land" in str(refusal.value)
    skipped = leaf.add_uk_purchase_report_leaf(
        root, population="root", facts=_facts(), required=False
    )
    assert skipped is root
    carried, _ = _fixed_root()
    assert leaf.NODE_ID in {
        node.id
        for node in leaf.add_uk_purchase_report_leaf(
            carried, population="root", facts=_facts(), required=False
        ).nodes
    }


def test_composition_refuses_a_flag_that_is_not_boolean_and_unusable_facts() -> None:
    flagged, _ = _fixed_root(dtypes={("person", "is_household_head"): "int64"})
    with pytest.raises(ValueError, match="reads it as a boolean"):
        leaf.add_uk_purchase_report_leaf(flagged, population="root", facts=_facts())
    root, _ = _fixed_root()
    facts = _facts()
    emptied = replace(
        facts,
        additional_dwelling_purchases=np.nansum(facts.purchases_by_age, axis=1) + 1e6,
    )
    with pytest.raises(ValueError, match="no main-home purchases"):
        leaf.add_uk_purchase_report_leaf(root, population="root", facts=emptied)


# ----------------------------------------------------------------------------
# The release


@pytest.mark.parametrize(
    "column", [pp.PROBABILITY_COLUMN, pp.FIRST_PURCHASE_SHARE_COLUMN]
)
def test_the_release_accepts_each_rate_column_only_as_an_allowed_extra(
    column,
) -> None:
    reference = {"household.household_id", "household.main_residence_value"}
    released = {
        f"household.{pp.PROBABILITY_COLUMN}",
        f"household.{pp.FIRST_PURCHASE_SHARE_COLUMN}",
    }
    candidate = reference | released
    assert released <= set(UK_ALLOWED_EXTRA_EXPORT_COLUMNS)
    assert uk_export_surface_gate(candidate, reference).passed
    assert not uk_export_surface_gate(
        candidate,
        reference,
        allowed_extra_columns=tuple(
            name
            for name in UK_ALLOWED_EXTRA_EXPORT_COLUMNS
            if name != f"household.{column}"
        ),
    ).passed
