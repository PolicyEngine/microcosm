"""Who stays in the Marketplace at full price once the credit is gone (#2373).

``derive_us_aca_price_response_inputs`` gives
``takes_up_unsubsidized_aca_marketplace`` to the credit takers whose place in
the queue of takers (their draw as a share of the reference probability) is
below their stay rate. All tables here are made up. Unless a test says
otherwise, one holds 100 takers with a credit, in one State and one band, with
equal weights and rising draws, and nobody reports coverage, so the places are
0.005, 0.015, ... 0.995.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import aca_take_up
from microcosm.build.us_runtime.aca_take_up import (
    FULL_PRICE_STAY_RATE_400_500,
    FULL_PRICE_STAY_RATE_GT_500,
    PRICE_RESPONSE_COSHARE,
    PRICE_RESPONSE_NET_PREMIUM_SHARE,
    PRICE_RESPONSE_ZERO_PREMIUM,
    US_ACA_FPL_BANDS,
    US_ACA_FPL_UNKNOWN_BAND,
    US_ACA_PRICE_RESPONSE_OUTPUT_COLUMNS,
    classify_aca_fpl_band,
    derive_us_aca_price_response_inputs,
    us_aca_full_price_stay_rate,
    us_aca_full_price_stayers,
)

ID = "tax_unit_id"
TAKE_UP = "takes_up_aca_if_eligible"
YES = "takes_up_unsubsidized_aca_marketplace"
REPORTS_SUBSIDIZED = "reported_has_subsidized_marketplace_health_coverage_at_interview"
REPORTS_FULL_PRICE = (
    "reported_has_unsubsidized_marketplace_health_coverage_at_interview"
)
DRAW, P_REF, S_REF, F_REF = US_ACA_PRICE_RESPONSE_OUTPUT_COLUMNS
FPG = 15_060.0

#: The unit most tests use: 450% of the poverty line, half its premium paid by
#: the credit, stay rate 0.52.
AT_400_500 = {"magi": 67_770.0, "slcsp": 12_000.0, "credit": 6_000.0}


def _units(
    *,
    magi: float,
    slcsp: float,
    credit: float,
    count: int = 100,
    first_id: int = 1,
    takes_credit: bool = True,
) -> pd.DataFrame:
    """``count`` tax units of one kind, with rising draws."""

    draws = (np.arange(count) + 0.5) / count
    return pd.DataFrame(
        {
            ID: np.arange(first_id, first_id + count, dtype=np.int64),
            "state_fips": ["12"] * count,
            "aca_fpl_band": classify_aca_fpl_band(np.full(count, magi / FPG)),
            "is_aca_ptc_eligible": [credit > 0.0] * count,
            TAKE_UP: [takes_credit and credit > 0.0] * count,
            YES: [False] * count,
            REPORTS_SUBSIDIZED: [False] * count,
            REPORTS_FULL_PRICE: [False] * count,
            "tax_unit_weight": np.full(count, 10.0 if credit > 0.0 else 0.0),
            "aca_unsubsidized_person_weight": np.full(
                count, 0.0 if credit > 0.0 else 10.0
            ),
            "stable_tax_unit_draw": draws,
            "aca_fill_draw": draws,
            "aca_ptc_slcsp": np.full(count, slcsp),
            "assigned_aca_ptc": np.full(count, credit),
            "aca_magi": np.full(count, magi),
            "aca_fpg": np.full(count, FPG),
        }
    )


def _together(*tables: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(tables, ignore_index=True)


def _with_refusers() -> pd.DataFrame:
    """100 takers of the 400% to 500% unit, then 50 that refused the credit."""

    return _together(
        _units(**AT_400_500),
        _units(**AT_400_500, count=50, first_id=101, takes_credit=False),
    )


def _without_a_credit() -> pd.DataFrame:
    """Five units with no credit; 201 and 204 buy a plan at full price."""

    units = _units(magi=150_000.0, slcsp=6_000.0, credit=0.0, count=5, first_id=201)
    units[YES] = units[ID].isin([201, 204])
    return units


def _yes_ids(units: pd.DataFrame) -> set[int]:
    return set(units.loc[units[YES], ID])


# ---------------------------------------------------------------------------
# 1. The rates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("band", "magi", "slcsp", "credit", "rate", "rounding", "yes"),
    [
        ("gt_500", 82_830.0, 12_000.0, 5_000.0, 0.61, 0.0, 61),
        ("400_500", 67_770.0, 12_000.0, 6_000.0, 0.52, 0.0, 52),
        # The price response alone is 0.216 here, below 0.52.
        ("300_400", 52_710.0, 12_000.0, 8_000.0, 0.52, 0.0, 52),
        ("300_400", 52_710.0, 4_500.0, 500.0, 0.819, 5e-4, 82),
        ("250_300", 40_000.0, 6_000.0, 3_600.0, 0.297, 5e-4, 30),
        # A zero-dollar premium in 2024, so the 0.18 term applies.
        ("100_150", 20_000.0, 6_000.0, 6_000.0, 0.065, 5e-4, 7),
        # A premium of one cent counts as zero, as in the engine. Without the
        # 0.18 the rate would be 0.078, and eight would stay.
        ("100_150", 20_000.0, 6_000.0, 5_999.99, 0.065, 5e-4, 7),
        # The premium is above income, so its share is clipped at 1.
        ("lt_100", 10_000.0, 20_000.0, 20_000.0, 0.0056, 5e-5, 1),
        # The premium is below the poverty line, and its share is taken of that
        # line, as in the engine. As a share of income alone, one would stay.
        ("lt_100", 8_000.0, 6_000.0, 6_000.0, 0.0462, 5e-5, 5),
    ],
)
def test_each_band_keeps_its_share_of_the_queue(
    band: str,
    magi: float,
    slcsp: float,
    credit: float,
    rate: float,
    rounding: float,
    yes: int,
) -> None:
    units = _units(magi=magi, slcsp=slcsp, credit=credit)
    assert set(units["aca_fpl_band"]) == {band}

    out = derive_us_aca_price_response_inputs(units)

    places = out[DRAW].to_numpy(dtype=np.float64) / out[P_REF].to_numpy(np.float64)
    np.testing.assert_allclose(places, (np.arange(100) + 0.5) / 100, atol=2e-5)
    full_share = np.full(100, min(slcsp / max(magi, FPG), 1.0))
    rates = us_aca_full_price_stay_rate(
        out["aca_fpl_band"], full_share, out[S_REF], out[F_REF]
    )
    np.testing.assert_allclose(rates, rate, rtol=0.0, atol=rounding)
    # The front of the queue stays, and nobody behind it.
    assert out[YES].dtype == bool
    assert out[YES].tolist() == [True] * yes + [False] * (100 - yes)


def test_only_bands_over_300_percent_leave_the_price_response() -> None:
    """Every other band, and an unknown one, gets the engine's response."""

    bands = np.array([*US_ACA_FPL_BANDS, US_ACA_FPL_UNKNOWN_BAND], dtype=object)
    full_share, s_ref, f_ref = (np.full(len(bands), x) for x in (0.2, 0.05, 0.25))
    response = np.exp(-(3.5 * 0.15 + 1.5 * 0.75))
    assert response == pytest.approx(0.192, abs=5e-4)

    rates = us_aca_full_price_stay_rate(bands, full_share, s_ref, f_ref)

    assert dict(zip(bands, rates, strict=True)) == pytest.approx(
        {
            "lt_100": response,
            "100_150": response,
            "150_200": response,
            "200_250": response,
            "250_300": response,
            "300_400": 0.52,
            "400_500": 0.52,
            "gt_500": 0.61,
            US_ACA_FPL_UNKNOWN_BAND: response,
        }
    )


# ---------------------------------------------------------------------------
# 2. Refusers
# ---------------------------------------------------------------------------


def test_a_unit_that_refused_the_credit_never_gets_a_yes() -> None:
    out = derive_us_aca_price_response_inputs(_with_refusers())

    refusers = out[ID].gt(100)
    assert int(out[YES].sum()) == 52
    assert not out.loc[refusers, YES].any()
    assert not out.loc[refusers, TAKE_UP].any()
    assert out.loc[~refusers, TAKE_UP].all()


def test_no_stay_rate_can_give_a_refuser_a_yes(monkeypatch) -> None:
    """The rule reads the take-up flag, not only the draw: a rate above 1
    reaches past the takers' part of the queue into the refusers'."""

    monkeypatch.setattr(
        aca_take_up,
        "us_aca_full_price_stay_rate",
        lambda bands, *_shares: np.full(len(bands), 10.0),
    )
    out = derive_us_aca_price_response_inputs(_with_refusers())

    assert _yes_ids(out) == set(range(1, 101))
    assert set(out.loc[out[TAKE_UP], ID]) == set(range(1, 101))


# ---------------------------------------------------------------------------
# 3 to 5. The queue is the one the file holds
# ---------------------------------------------------------------------------


def test_places_in_the_queue_are_weighted() -> None:
    """Weights 40, 50 and 10 put the takers at 0.20, 0.65 and 0.95. Counted
    without weights they would be at 0.17, 0.50 and 0.83, and two would stay."""

    units = _units(**AT_400_500, count=3)
    units["tax_unit_weight"] = [40.0, 50.0, 10.0]

    out = derive_us_aca_price_response_inputs(units)

    # Fewer than 10 rows, so the band's national rate, 1 here.
    assert out[P_REF].tolist() == [1.0, 1.0, 1.0]
    np.testing.assert_allclose(out[DRAW], [0.20, 0.65, 0.95], atol=2e-5)
    assert out[YES].tolist() == [True, False, False]


def test_units_that_report_the_coverage_stay_first() -> None:
    """The 30 that report subsidized coverage have the highest draws of the
    100, and the queue puts them at its front all the same."""

    units = _units(**AT_400_500)
    units[REPORTS_SUBSIDIZED] = units[ID].gt(70)

    out = derive_us_aca_price_response_inputs(units)

    assert int(out[YES].sum()) == 52
    assert out.loc[out[REPORTS_SUBSIDIZED], YES].all()
    # The other 22 are the next in the queue.
    assert _yes_ids(out) == set(range(1, 23)) | set(range(71, 101))


def test_every_stayer_also_survives_a_small_cut_in_the_engine() -> None:
    """``effective_takes_up_aca`` keeps the takers with a draw below
    ``p_ref * exp(-dq)`` when a credit shrinks. Nobody who leaves on a small
    cut is among those who stay without any credit. A large cut that
    leaves some credit can send more away than this rule does."""

    out = derive_us_aca_price_response_inputs(_units(**AT_400_500))

    kept = out[DRAW] < out[P_REF] * np.exp(-0.5)
    assert int(kept.sum()) == 61
    assert int(out[YES].sum()) == 52
    assert kept[out[YES]].all()


# ---------------------------------------------------------------------------
# 6. Nothing else moves
# ---------------------------------------------------------------------------


def test_only_the_yes_differs_from_a_run_without_the_rule(monkeypatch) -> None:
    """A table with every kind of unit: takers, refusers, and units without a
    credit, two of which buy a plan."""

    units = _together(_with_refusers(), _without_a_credit())
    before = units.copy(deep=True)
    with_rule = derive_us_aca_price_response_inputs(units)
    monkeypatch.setattr(
        aca_take_up,
        "us_aca_full_price_stay_rate",
        lambda bands, *_shares: np.zeros(len(bands)),
    )
    without = derive_us_aca_price_response_inputs(units)

    assert int(with_rule[YES].sum()) == 54
    assert without[YES].tolist() == units[YES].tolist()
    # Same rows, column order and types, and every other value to the last bit.
    assert list(with_rule.columns) == list(without.columns)
    assert list(with_rule.columns) == [
        *units.columns,
        *US_ACA_PRICE_RESPONSE_OUTPUT_COLUMNS,
    ]
    assert with_rule.dtypes.tolist() == without.dtypes.tolist()
    assert with_rule.index.equals(without.index)
    for column in with_rule.columns.drop(YES):
        one, other = with_rule[column].to_numpy(), without[column].to_numpy()
        if one.dtype == object:
            assert one.tolist() == other.tolist(), column
        else:
            assert one.tobytes() == other.tobytes(), column
    # The rule leaves its input alone, and a table without rows gets the types,
    # a yes without a type of its own included.
    pd.testing.assert_frame_equal(units, before)
    empty = derive_us_aca_price_response_inputs(units.iloc[:0].astype({YES: object}))
    assert empty.empty
    assert empty.dtypes.to_dict() == with_rule.dtypes.to_dict()


# ---------------------------------------------------------------------------
# 7. Units without a credit, and finding the stayers again
# ---------------------------------------------------------------------------


def test_buyers_without_a_credit_are_as_they_were_and_are_not_stayers() -> None:
    units = _together(_units(**AT_400_500), _without_a_credit())
    out = derive_us_aca_price_response_inputs(units)

    assert _yes_ids(out) & set(range(201, 206)) == {201, 204}
    assert int(out[YES].sum()) == 54
    assert out.loc[out[ID].gt(200), F_REF].tolist() == [1.0] * 5
    stayers = us_aca_full_price_stayers(out)
    assert stayers.dtype == bool
    assert set(out.loc[stayers, ID]) == set(range(1, 53))

    # A draw of -1 means that the unit has no draw, so its yes isn't found.
    without_a_draw = out.copy()
    without_a_draw.loc[0, DRAW] = -1.0
    assert bool(without_a_draw.loc[0, YES])
    found = us_aca_full_price_stayers(without_a_draw)
    assert set(without_a_draw.loc[found, ID]) == set(range(2, 53))

    # A draw of exactly 0 is a draw: the derivation gives it to a unit without
    # weight that reports the coverage.
    a_zero_draw = out.copy()
    a_zero_draw.loc[0, DRAW] = 0.0
    found = us_aca_full_price_stayers(a_zero_draw)
    assert set(a_zero_draw.loc[found, ID]) == set(range(1, 53))


def test_a_credit_too_small_to_lower_the_coshare_gives_no_yes() -> None:
    """Its co-share rounds to 1, the mark of a unit without a credit, so a yes
    here could never be found again and set back."""

    units = _units(magi=67_770.0, slcsp=12_000.0, credit=1e-4)
    out = derive_us_aca_price_response_inputs(units)

    assert out["is_aca_ptc_eligible"].all() and out[TAKE_UP].all()
    assert out[F_REF].tolist() == [1.0] * 100
    assert not out[YES].any()


def test_the_stayers_need_the_columns_that_mark_them() -> None:
    out = derive_us_aca_price_response_inputs(_units(**AT_400_500))
    with pytest.raises(ValueError, match=f"require tax_unit column.*{F_REF}"):
        us_aca_full_price_stayers(out.drop(columns=[F_REF]))


# ---------------------------------------------------------------------------
# 8 and 9. Order of rows, stated numbers
# ---------------------------------------------------------------------------


def test_the_order_of_rows_does_not_matter() -> None:
    units = _units(**AT_400_500)
    shuffled = units.sample(frac=1.0, random_state=2373).reset_index(drop=True)
    assert shuffled[ID].tolist() != units[ID].tolist()

    out = derive_us_aca_price_response_inputs(shuffled)

    assert out[ID].tolist() == shuffled[ID].tolist()
    assert _yes_ids(out) == set(range(1, 53))


def test_the_rates_follow_from_the_published_counts() -> None:
    assert FULL_PRICE_STAY_RATE_400_500 == 0.52
    assert FULL_PRICE_STAY_RATE_GT_500 == 0.61
    assert PRICE_RESPONSE_NET_PREMIUM_SHARE == 3.5
    assert PRICE_RESPONSE_COSHARE == 1.5
    assert PRICE_RESPONSE_ZERO_PREMIUM == 0.18
    assert round(1 - 0.388 / 0.808, 2) == FULL_PRICE_STAY_RATE_400_500
    assert round(1 - 0.196 / 0.504, 2) == FULL_PRICE_STAY_RATE_GT_500
    # The falls and the shares, from the counts the module's comment gives.
    assert round(1 - 401_088 / 655_697, 3) == 0.388
    assert round(1 - 664_457 / 826_000, 3) == 0.196
    assert round(0.43 * 2_144_000 / (0.32 * 3_563_600), 3) == 0.808
    assert round(0.57 * 2_144_000 / (0.68 * 3_563_600), 3) == 0.504
