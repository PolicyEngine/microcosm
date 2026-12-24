"""Annual property purchases, ported from uk-data#573 (microcosm#1095)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.replicate_strata import replicate_strata
from microcosm.build.uk_runtime import property_purchases as pp
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.frame import WeightKind
from test_support.microcosm_build.frame_contents import (
    with_platform_independent_floats,
    with_receipts,
)
from test_support.microcosm_build.step_table_sharing import (
    SharingStep,
    check_input_unchanged_and_receipts_carried,
    check_no_fragmentation_warning,
    check_recorded_contents,
    check_result_shares_unchanged_columns,
    on_this_machine,
)

_HRAD = "hmrc.stamp_taxes_2024_25.table_6b.hrad.fy2024"
_RES_IND = "hmrc.stamp_taxes_2024_25.table_8a.individuals.fy2024"
_RES_OTHER = "hmrc.stamp_taxes_2024_25.table_8a.other_buyers.fy2024"
_NONRES_IND = "hmrc.stamp_taxes_2024_25.table_8b.individuals.fy2024"
#: Table 6b's ten bands (count, value in GBP m), and the five above GBP 2m.
_HRAD_BANDS = {
    "gbp_250k_or_less": (1_000.0, 150.0),
    "gbp_250k_to_500k": (500.0, 180.0),
    "gbp_500k_to_1m": (200.0, 140.0),
    "gbp_1m_to_1_5m": (40.0, 48.0),
    "gbp_1_5m_to_2m": (20.0, 35.0),
    "gbp_2m_to_3m": (8.0, 20.0),
    "gbp_3m_to_4m": (4.0, 14.0),
    "gbp_4m_to_5m": (2.0, 9.0),
    "gbp_5m_to_10m": (2.0, 14.0),
    "over_gbp_10m": (1.0, 15.0),
}
_NONRES_BANDS = {
    "gbp_250k_or_less": (300.0, 25.0),
    "gbp_250k_to_500k": (60.0, 21.0),
    "gbp_500k_to_1m": (25.0, 18.0),
    "gbp_1m_to_1_5m": (8.0, 10.0),
    "gbp_1_5m_to_2m": (4.0, 7.0),
    "over_gbp_2m": (6.0, 30.0),
}


def _row(record_set: str, concept: str, band: str, value: float) -> dict:
    return {
        "concept": concept,
        "layout": {"record_set_id": record_set, "groupby_value_id": band},
        "value": value,
    }


def _rows() -> list[dict]:
    rows = []
    for band, (count, value) in _HRAD_BANDS.items():
        rows.append(_row(_HRAD, "hmrc.sdlt.hrad_transactions", band, count))
        rows.append(_row(_HRAD, "hmrc.sdlt.hrad_property_value", band, value * 1e6))
    rows.append(_row(_HRAD, "hmrc.sdlt.hrad_transactions", "all_price_bands", 1_800.0))
    rows.append(_row(_HRAD, "hmrc.sdlt.hrad_property_value", "all_price_bands", 625e6))
    # Gross HRAD receipts: GBP 6,000 a transaction and 4p a pound in the nil band.
    rows.append(_row(_HRAD, "hmrc.sdlt.hrad_receipts_gross", "gbp_250k_or_less", 6e6))
    rows.append(_row(_HRAD, "hmrc.sdlt.hrad_receipts_gross", "all_price_bands", 25e6))
    for record_set, count, value in (
        (_RES_IND, 9_000.0, 3_000e6),
        (_RES_OTHER, 1_000.0, 1_000e6),
    ):
        rows.append(
            _row(record_set, "hmrc.sdlt.transactions", "all_price_bands", count)
        )
        rows.append(
            _row(record_set, "hmrc.sdlt.property_value", "all_price_bands", value)
        )
    # Other buyers' nil-band receipts, GBP 1.2m, are 200 HRAD transactions and
    # GBP 30m at the band's gross receipts per transaction and per pound.
    rows.append(_row(_RES_OTHER, "hmrc.sdlt.transactions", "gbp_250k_or_less", 400.0))
    rows.append(_row(_RES_OTHER, "hmrc.sdlt.receipts", "gbp_250k_or_less", 1.2e6))
    rows.append(_row(_RES_OTHER, "hmrc.sdlt.receipts", "all_price_bands", 5e6))
    for band, (count, value) in _NONRES_BANDS.items():
        rows.append(_row(_NONRES_IND, "hmrc.sdlt.transactions", band, count))
        rows.append(_row(_NONRES_IND, "hmrc.sdlt.property_value", band, value * 1e6))
    rows.append(_row(_NONRES_IND, "hmrc.sdlt.transactions", "all_price_bands", 400.0))
    rows.append(_row(_NONRES_IND, "hmrc.sdlt.property_value", "all_price_bands", 110e6))
    return rows


def test_targets_allocate_the_nil_rate_band_from_receipts_and_combine_top_bands() -> (
    None
):
    targets = pp.property_purchase_targets_from_rows(_rows())
    additional = targets.additional_residential
    # At or below GBP 250,000 households take Table 6b's band less the 200
    # transactions and GBP 30m other buyers' receipts imply; above it,
    # individuals' Table 8a shares of Table 6b (uk-data#573).
    assert additional.transactions == pytest.approx(
        (1_800.0 - 1_000.0) * 9_000 / 10_000 + 1_000.0 - 200.0
    )
    assert additional.value == pytest.approx(
        (625e6 - 150e6) * 3_000 / 4_000 + 150e6 - 30e6
    )
    assert additional.band_ids == pp.PROPERTY_PURCHASE_BAND_IDS
    assert additional.band_transactions[0] == pytest.approx(800.0)
    assert additional.band_values[0] == pytest.approx(120e6)
    assert additional.band_transactions[1] == pytest.approx(500.0 * 0.9)
    # The five bands above GBP 2m become one: 8+4+2+2+1 transactions.
    assert additional.band_transactions[-1] == pytest.approx(17.0 * 0.9)
    assert additional.band_values[-1] == pytest.approx(72e6 * 0.75)
    assert targets.derivation["nil_band_other_buyers_hrad_transactions"] == (
        pytest.approx(200.0)
    )
    assert targets.derivation["nil_band_other_buyers_hrad_value"] == (
        pytest.approx(30e6)
    )
    assert targets.derivation["nil_band_other_buyers_hrad_transaction_share"] == (
        pytest.approx(0.5)
    )
    assert targets.derivation["nil_band_households_hrad_transaction_share"] == (
        pytest.approx(0.8)
    )
    assert additional.minimum_price == pp.HMRC_SDLT_MINIMUM_CONSIDERATION
    non_residential = targets.non_residential
    assert non_residential.transactions == 400.0
    assert non_residential.value == pytest.approx(110e6)
    assert non_residential.band_transactions == tuple(
        count for count, _ in _NONRES_BANDS.values()
    )
    assert targets.derivation["residential_individuals_transaction_share"] == 0.9
    assert targets.derivation["residential_individuals_value_share"] == 0.75


def test_targets_refuse_nil_band_receipts_beyond_other_buyers_transactions() -> None:
    rows = [
        _row(_RES_OTHER, "hmrc.sdlt.receipts", "gbp_250k_or_less", 3e6)
        if row["layout"]["record_set_id"] == _RES_OTHER
        and row["concept"] == "hmrc.sdlt.receipts"
        and row["layout"]["groupby_value_id"] == "gbp_250k_or_less"
        else row
        for row in _rows()
    ]
    # GBP 3m implies 500 HRAD transactions, more than other buyers' 400.
    with pytest.raises(ValueError, match="imply HRAD outside"):
        pp.property_purchase_targets_from_rows(rows)


def test_targets_round_trip_through_the_payload() -> None:
    targets = pp.property_purchase_targets_from_rows(_rows())
    assert pp.UKPropertyPurchaseTargets.from_payload(targets.payload()) == targets


def test_targets_refuse_missing_totals_duplicates_and_odd_bands() -> None:
    rows = [row for row in _rows() if row["layout"]["record_set_id"] != _RES_OTHER]
    with pytest.raises(ValueError, match="carries no"):
        pp.property_purchase_targets_from_rows(rows)
    rows = _rows()
    rows.append(_row(_NONRES_IND, "hmrc.sdlt.transactions", "gbp_250k_or_less", 1.0))
    with pytest.raises(ValueError, match="repeats band"):
        pp.property_purchase_targets_from_rows(rows)
    rows = [
        row
        for row in _rows()
        if not (
            row["layout"]["record_set_id"] == _HRAD
            and row["layout"]["groupby_value_id"] == "over_gbp_10m"
        )
    ]
    with pytest.raises(ValueError, match="bands to combine are missing"):
        pp.property_purchase_targets_from_rows(rows)


def _target(
    transactions: float = 30.0, value: float = 9e6
) -> pp.UKPropertyPurchaseTarget:
    return pp.UKPropertyPurchaseTarget(
        property_type="additional_residential",
        transactions=transactions,
        value=value,
        band_ids=pp.PROPERTY_PURCHASE_BAND_IDS,
        band_transactions=(50.0, 30.0, 10.0, 5.0, 3.0, 2.0),
        band_values=(10e6, 12e6, 8e6, 6e6, 5e6, 8e6),
        minimum_price=40_000.0,
    )


def _inputs(n: int = 400, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    stock = np.where(rng.random(n) < 0.6, rng.lognormal(12.5, 1.0, n), 0.0)
    stock[:5] = 30_000.0  # below the floor: never eligible
    weights = rng.uniform(0.5, 2.0, n)
    weights[5] = 0.0  # zero weight: never buys
    stock[5] = 500_000.0
    sdlt = rng.random(n) < 0.85
    return {
        "stock": stock,
        "weights": weights,
        "sdlt_mask": sdlt,
        "event_uniforms": rng.random(n),
        "price_uniforms": rng.random(n),
        # Each row its own source household.
        "source_ids": np.arange(n),
    }


def test_prices_fit_the_count_and_value_within_the_floor_and_the_stock() -> None:
    inputs = _inputs()
    target = _target()
    result = pp.impute_property_purchase_prices(**inputs, target=target)
    prices = result.prices
    bought = prices > 0
    fitted = bought & inputs["sdlt_mask"]
    weights = inputs["weights"]
    # The closest attainable count, and the value fitted exactly.
    assert abs(weights[fitted].sum() - target.transactions) <= weights.max()
    assert float(np.dot(prices, weights * inputs["sdlt_mask"])) == pytest.approx(
        target.value, rel=1e-8
    )
    assert np.all(prices[bought] >= target.minimum_price)
    assert np.all(prices <= inputs["stock"] + 1e-6)
    assert not bought[:6].any()  # below the floor, or at zero weight
    assert result.receipt["fitted_value"] == pytest.approx(target.value, rel=1e-8)
    assert result.receipt["purchaser_support"] in {"<3", "3-9", "10-29", "30+"}


@pytest.mark.parametrize("clones", (2, 4))
def test_each_clone_s_purchases_are_fitted_on_their_own(clones: int) -> None:
    """On geographic clones each clone's purchasers and prices are fitted to
    the targets on that clone's households, at one-clone weights, so clone 0
    buys what a one-clone frame buys whatever stock the other clones hold
    (microcosm#1815). One fit over every clone moves clone 0's purchases."""

    alone_inputs = _inputs()
    target = _target()
    alone = pp.impute_property_purchase_prices(**alone_inputs, target=target)
    n = len(alone_inputs["stock"])
    rng = np.random.default_rng(11)
    pool = {
        "stock": np.concatenate(
            [
                alone_inputs["stock"],
                *(
                    alone_inputs["stock"] * rng.lognormal(0.0, 0.7, n)
                    for _ in range(1, clones)
                ),
            ]
        ),
        "weights": np.tile(alone_inputs["weights"], clones) / clones,
        "sdlt_mask": np.tile(alone_inputs["sdlt_mask"], clones),
        "event_uniforms": np.concatenate(
            [alone_inputs["event_uniforms"], rng.random(n * (clones - 1))]
        ),
        "price_uniforms": np.concatenate(
            [alone_inputs["price_uniforms"], rng.random(n * (clones - 1))]
        ),
        "source_ids": np.tile(alone_inputs["source_ids"], clones),
    }
    strata = replicate_strata(np.repeat(np.arange(clones), n), rows=n * clones)

    within = pp.impute_property_purchase_prices_within_clones(
        **pool, target=target, strata=strata
    )

    assert within.prices[:n].tobytes() == alone.prices.tobytes()
    block = within.receipt.pop("clones")
    assert within.receipt == alone.receipt
    assert block["largest_transactions_relative_deviation"] >= abs(
        alone.receipt["fitted_transactions"] / target.transactions - 1.0
    )
    assert 0.0 <= block["largest_value_shortfall_share"] <= 1.0
    # Every clone meets the value target at one-clone weights.
    for index in range(clones):
        rows = np.repeat(np.arange(clones), n) == index
        value = float(
            np.dot(
                within.prices[rows],
                pool["weights"][rows] * clones * pool["sdlt_mask"][rows],
            )
        )
        assert value == pytest.approx(target.value, rel=1e-8)
    pooled = pp.impute_property_purchase_prices(**pool, target=target)
    assert pooled.prices[:n].tobytes() != alone.prices.tobytes()


def test_one_stratum_is_the_plain_purchase_fit() -> None:
    inputs = _inputs()
    target = _target()
    alone = pp.impute_property_purchase_prices(**inputs, target=target)
    for labels in (None, np.zeros(len(inputs["stock"]), dtype=np.int64)):
        within = pp.impute_property_purchase_prices_within_clones(
            **inputs,
            target=target,
            strata=replicate_strata(labels, rows=len(inputs["stock"])),
        )
        assert within.prices.tobytes() == alone.prices.tobytes()
        assert within.receipt == alone.receipt


def test_the_threshold_applies_outside_the_fit_regions() -> None:
    inputs = _inputs()
    inputs["sdlt_mask"] = np.ones_like(inputs["sdlt_mask"])
    inputs["sdlt_mask"][-50:] = False
    result = pp.impute_property_purchase_prices(**inputs, target=_target())
    outside = result.prices[-50:] > 0
    # Scotland and Wales buy at the same hazard and threshold, unfitted.
    assert outside.any()
    assert result.receipt["outside_sdlt_regions_support"] in {
        "<3",
        "3-9",
        "10-29",
        "30+",
    }


def test_receipt_cells_on_fewer_than_three_sources_are_banded() -> None:
    # UKDS disclosure control: a weighted figure one or two source
    # households carry is "<3", and so is anything derived from it.
    inputs = _inputs()
    inputs["sdlt_mask"] = np.ones_like(inputs["sdlt_mask"])
    inputs["sdlt_mask"][-50:] = False
    n = len(inputs["stock"])
    # Every row outside the fit regions belongs to one of two households.
    sources = np.arange(n)
    sources[-50:] = 10_000 + np.arange(50) % 2
    result = pp.impute_property_purchase_prices(
        **{**inputs, "source_ids": sources}, target=_target()
    )
    receipt = result.receipt
    assert (result.prices[-50:] > 0).any()
    assert receipt["outside_sdlt_regions_support"] == "<3"
    assert receipt["purchases_outside_sdlt_regions_weight"] == "<3"
    assert receipt["fitted_value"] == pytest.approx(9e6, rel=1e-8)
    # Every fit-region row belongs to one of two households.
    few = np.arange(n) % 2
    result = pp.impute_property_purchase_prices(
        **{**inputs, "source_ids": few}, target=_target()
    )
    for field in (
        "fitted_transactions",
        "fitted_value",
        "value_shortfall_share",
        "eligible_owner_weight",
        "event_rate",
        "price_scale",
    ):
        assert result.receipt[field] == "<3", field
    assert result.receipt["purchaser_support"] == "<3"


def _capped_inputs(capped: int, uncapped: int) -> dict[str, np.ndarray]:
    """Every row buys in the fit regions: ``capped`` rows hold the £40,000
    floor, so they buy at their stock at any scale, and ``uncapped`` rows hold
    more than any band draw."""

    n = capped + uncapped
    rng = np.random.default_rng(13)
    return {
        "stock": np.r_[np.full(capped, 40_000.0), np.full(uncapped, 1e9)],
        "weights": np.ones(n),
        "sdlt_mask": np.ones(n, dtype=bool),
        "event_uniforms": rng.random(n),
        "price_uniforms": rng.random(n),
    }


def _capped_receipt(capped: int, uncapped: int, sources: np.ndarray) -> dict:
    # A value the uncapped rows' scaled band draws make up beside the floor.
    target = _target(
        transactions=float(capped + uncapped),
        value=capped * 40_000.0 + uncapped * 480_000.0,
    )
    receipt = pp.impute_property_purchase_prices(
        **_capped_inputs(capped, uncapped), target=target, source_ids=sources
    ).receipt
    assert receipt["value_fit"] == "scaled_band_draws"
    return receipt


def test_the_stock_cap_share_counts_each_side_on_its_sources() -> None:
    # Twelve capped rows past three, but on two sources: the share is
    # withheld, though counting rows would give it.
    receipt = _capped_receipt(12, 28, np.r_[np.arange(12) % 2, 100 + np.arange(28)])
    assert receipt["stock_cap_support"] == "<3"
    assert receipt["weighted_share_at_stock_cap"] == "<3"
    # Three uncapped rows that copy two capped sources: the uncapped side rests
    # on two sources, so the share, which would give its weight back, is
    # withheld too.
    receipt = _capped_receipt(37, 3, np.r_[np.arange(37), np.array([0, 1, 1])])
    assert receipt["stock_cap_support"] == "10-49"
    assert receipt["weighted_share_at_stock_cap"] == "<3"
    # Both sides on three or more sources: the share is given.
    receipt = _capped_receipt(12, 28, np.arange(40))
    assert receipt["weighted_share_at_stock_cap"] == pytest.approx(12 / 40)


def test_a_fit_on_fewer_than_three_sources_withholds_the_share_at_the_cap() -> None:
    # At the stock cap every purchaser buys at its stock, so a share of 1.0
    # beside a "<3" fit would still say so: it is withheld.
    result = pp.impute_property_purchase_prices(
        **_capped_inputs(12, 0),
        target=_target(transactions=12.0, value=12 * 40_000.0 / 0.9),
        source_ids=np.arange(12) % 2,
    )
    assert result.receipt["value_fit"] == "stock_cap"
    assert result.receipt["purchaser_support"] == "<3"
    assert result.receipt["weighted_share_at_stock_cap"] == "<3"


def test_an_empty_cell_reads_zero() -> None:
    # No purchase outside the fit regions: 0 beside a zero weight, not "<3".
    receipt = _capped_receipt(12, 28, np.arange(40))
    assert receipt["purchases_outside_sdlt_regions_weight"] == 0.0
    assert receipt["outside_sdlt_regions_support"] == 0


def _non_buyer_receipt(buyers: int, others: int, sources: np.ndarray) -> dict:
    """Every row eligible in the fit regions; the ``others`` hold the latest
    events, so exactly ``buyers`` rows buy."""

    n = buyers + others
    uniforms = np.r_[np.full(buyers, 0.01), np.full(others, 0.99)]
    return pp.impute_property_purchase_prices(
        stock=np.full(n, 200_000.0),
        weights=np.ones(n),
        sdlt_mask=np.ones(n, dtype=bool),
        event_uniforms=uniforms,
        price_uniforms=np.random.default_rng(3).random(n),
        target=_target(transactions=float(buyers), value=buyers * 150_000.0),
        source_ids=sources,
    ).receipt


def test_the_eligible_weight_hides_a_small_side_that_does_not_buy() -> None:
    # Thirty-eight of forty eligible rows buy; the two that do not copy one
    # source. The eligible weight less the fitted transactions would give that
    # source's weight back, and so would the event rate: both are withheld.
    receipt = _non_buyer_receipt(38, 2, np.r_[np.arange(38), 100, 100])
    assert receipt["fitted_transactions"] == pytest.approx(38.0)
    assert receipt["eligible_owner_weight"] == "<3"
    assert receipt["event_rate"] == "<3"
    # Twenty-two others on their own sources: both are given.
    receipt = _non_buyer_receipt(38, 22, np.arange(60))
    assert receipt["eligible_owner_weight"] == pytest.approx(60.0)
    assert receipt["event_rate"] == pytest.approx(38 / 60)


def test_infeasible_targets_refuse() -> None:
    inputs = _inputs()
    with pytest.raises(ValueError, match="less weight than the purchase target"):
        pp.impute_property_purchase_prices(**inputs, target=_target(transactions=1e9))
    with pytest.raises(ValueError, match="carries less than 80%"):
        pp.impute_property_purchase_prices(**inputs, target=_target(value=1e15))
    with pytest.raises(ValueError, match="below the minimum transaction price"):
        pp.impute_property_purchase_prices(**inputs, target=_target(value=1.0))


def test_a_short_stock_buys_at_the_stock_and_records_the_shortfall() -> None:
    # María's ruling of 2026-10-16: where the purchasers' stock cannot carry
    # HMRC's value, each buys at its stock and the shortfall is recorded; the
    # stage refuses only below PURCHASE_MINIMUM_VALUE_SHARE of the value.
    inputs = _inputs()
    mask, _ = pp.select_property_purchasers(
        stock=inputs["stock"],
        weights=inputs["weights"],
        sdlt_mask=inputs["sdlt_mask"],
        event_uniforms=inputs["event_uniforms"],
        transactions=30.0,
        minimum_price=40_000.0,
        property_type="additional_residential",
    )
    fitted = mask & inputs["sdlt_mask"]
    capacity = float(np.dot(inputs["stock"], inputs["weights"] * fitted))
    result = pp.impute_property_purchase_prices(
        **inputs, target=_target(transactions=30.0, value=capacity / 0.9)
    )
    np.testing.assert_allclose(result.prices[mask], inputs["stock"][mask])
    assert not result.prices[~mask].any()
    receipt = result.receipt
    assert receipt["value_fit"] == "stock_cap"
    assert receipt["price_scale"] is None
    assert receipt["fitted_value"] == pytest.approx(capacity)
    assert receipt["value_shortfall_share"] == pytest.approx(0.1)
    assert receipt["weighted_share_at_stock_cap"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="carries less than 80%"):
        pp.impute_property_purchase_prices(
            **inputs, target=_target(transactions=30.0, value=capacity / 0.75)
        )
    fitted_in_full = pp.impute_property_purchase_prices(**inputs, target=_target())
    assert fitted_in_full.receipt["value_fit"] == "scaled_band_draws"
    assert fitted_in_full.receipt["value_shortfall_share"] == pytest.approx(0.0)


def _frame(n: int = 300, seed: int = 3, time_period: str = "2024"):
    rng = np.random.default_rng(seed)
    regions = np.array(
        ["LONDON", "SOUTH_EAST", "NORTHERN_IRELAND", "SCOTLAND", "WALES", "NORTH_WEST"]
    )
    household = pd.DataFrame(
        {
            "household_id": np.arange(1, n + 1, dtype="int64"),
            "source_household_id": np.arange(1, n + 1, dtype="int64"),
            "region": pd.array(regions[rng.integers(0, 6, n)], dtype="string"),
            "other_residential_property_value": np.where(
                rng.random(n) < 0.5, rng.lognormal(12.6, 0.8, n), 0.0
            ),
            "non_residential_property_value": np.where(
                rng.random(n) < 0.4, rng.lognormal(12.4, 0.9, n), 0.0
            ),
            # The main home the stage draws a purchase of (microcosm#1521).
            "tenure_type": pd.array(
                np.where(rng.random(n) < 0.7, "OWNED_OUTRIGHT", "RENT_PRIVATELY"),
                dtype="string",
            ),
            "main_residence_value": rng.lognormal(12.5, 0.6, n),
        }
    )
    benunit = pd.DataFrame({"benunit_id": np.arange(1, n + 1, dtype="int64")})
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, n + 1, dtype="int64"),
            "person_household_id": np.arange(1, n + 1, dtype="int64"),
            "person_benunit_id": np.arange(1, n + 1, dtype="int64"),
            "age": rng.integers(20, 85, n).astype("int64"),
            "is_household_head": np.ones(n, dtype=bool),
        }
    )
    return uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        time_period=time_period,
        weight_kind=WeightKind.DESIGN,
        household_weights=rng.uniform(1.0, 3.0, n),
    )


def _frame_targets(non_residential_value: float = 10e6) -> pp.UKPropertyPurchaseTargets:
    residential = _target(transactions=40.0, value=18e6)
    return pp.UKPropertyPurchaseTargets(
        additional_residential=residential,
        non_residential=pp.UKPropertyPurchaseTarget(
            property_type="non_residential",
            transactions=30.0,
            value=non_residential_value,
            band_ids=residential.band_ids,
            band_transactions=residential.band_transactions,
            band_values=residential.band_values,
            minimum_price=40_000.0,
        ),
    )


def test_the_stage_writes_both_purchases_and_conserves_mass() -> None:
    frame = _frame()
    result = pp.impute_property_purchases(frame, targets=_frame_targets())
    household = result.frame.table("household")
    # The stage appends its outputs in the declared order, which is the order
    # the graph appends a node's outputs in: a frame's identity covers the
    # order of its columns.
    assert list(household.columns) == [
        *frame.table("household").columns,
        *pp.PROPERTY_PURCHASES_OUTPUT_COLUMNS,
    ]
    assert np.all(
        household["additional_residential_property_purchased"]
        <= household["other_residential_property_value"] + 1e-6
    )
    assert np.all(
        household["non_residential_property_purchased"]
        <= household["non_residential_property_value"] + 1e-6
    )
    # Both kinds buy: positive prices, and the fit reaches its targets.
    for column in pp.PROPERTY_PURCHASE_PRICE_COLUMNS:
        assert (household[column] > 0).any(), column
    for kind in result.evidence()["kinds"]:
        assert kind["fitted_transactions"] > 0
        assert kind["fitted_value"] > 0
    record = result.frame.mass_log[-1]
    assert record.declared_factor == 1.0
    assert record.reason == pp.PROPERTY_PURCHASES_MASS_CHANGE_REASON
    assert record.old_total == pytest.approx(record.new_total)
    evidence = result.evidence()
    assert [kind["property_type"] for kind in evidence["kinds"]] == [
        "additional_residential",
        "non_residential",
    ]


def test_the_stage_fits_one_kind_at_its_stock_beside_one_it_scales() -> None:
    # As on the national spine: the non-residential purchasers' stock carries
    # nine tenths of the value, so they buy at it, while additional dwellings
    # fit their value with scaled band draws.
    frame = _frame()
    household = frame.table("household")
    weights = np.asarray(frame.weights_for("household").values)
    sdlt = pp.sdlt_region_mask(household["region"])
    kind = next(k for k in pp.PROPERTY_PURCHASE_KINDS if k.name == "non_residential")
    stock = household[kind.stock].to_numpy(dtype=float)
    event_uniforms, _ = pp.property_purchase_uniforms(
        household["household_id"].to_numpy(), kind
    )
    purchased, _ = pp.select_property_purchasers(
        stock=stock,
        weights=weights,
        sdlt_mask=sdlt,
        event_uniforms=event_uniforms,
        transactions=30.0,
        minimum_price=40_000.0,
        property_type=kind.name,
    )
    capacity = float(np.dot(stock, weights * (purchased & sdlt)))
    result = pp.impute_property_purchases(
        frame, targets=_frame_targets(non_residential_value=capacity / 0.9)
    )
    kinds = {k["property_type"]: k for k in result.evidence()["kinds"]}
    assert kinds["additional_residential"]["value_fit"] == "scaled_band_draws"
    assert kinds["non_residential"]["value_fit"] == "stock_cap"
    assert kinds["non_residential"]["value_shortfall_share"] == pytest.approx(0.1)
    after = result.frame.table("household")
    np.testing.assert_allclose(
        after[kind.output].to_numpy()[purchased], stock[purchased]
    )


def test_the_packaged_targets_allocate_the_nil_rate_band_from_receipts() -> None:
    # The vendored HMRC Stamp Tax rows (2024-25, corrected): Table 6b's
    # 211,700 HRAD transactions and GBP 77.97bn, 113,500 and GBP 16.635bn of
    # them at or below GBP 250,000 with GBP 625m gross receipts; Table 8a's
    # individuals' shares 925,100 / 1,049,600 and GBP 335.515bn / 380.205bn; and
    # other buyers' GBP 265m of receipts in that band.
    targets = pp.load_property_purchase_targets()
    additional = targets.additional_residential
    other_count = 265e6 * 113_500 / 625e6
    other_value = 265e6 * 16.635e9 / 625e6
    assert additional.transactions == pytest.approx(
        (211_700 - 113_500) * 925_100 / 1_049_600 + 113_500 - other_count, rel=1e-9
    )
    assert additional.value == pytest.approx(
        (77.97e9 - 16.635e9) * 335.515e9 / 380.205e9 + 16.635e9 - other_value,
        rel=1e-9,
    )
    # Both stay above uk-data#573's household lower bounds.
    assert additional.transactions > 87_200 and additional.value > 33.28e9
    non_residential = targets.non_residential
    assert non_residential.transactions == pytest.approx(25_000.0)
    assert non_residential.value == pytest.approx(7.64e9)
    assert additional.band_ids == pp.PROPERTY_PURCHASE_BAND_IDS


def test_draws_are_keyed_by_household_identity() -> None:
    ids = np.arange(1, 501, dtype="int64")
    subset = ids[::3]
    for kind in pp.PROPERTY_PURCHASE_KINDS:
        full_event, full_price = pp.property_purchase_uniforms(ids, kind)
        part_event, part_price = pp.property_purchase_uniforms(subset, kind)
        # A household's uniforms do not depend on which others are drawn.
        np.testing.assert_array_equal(full_event[::3], part_event)
        np.testing.assert_array_equal(full_price[::3], part_price)
        assert not np.allclose(full_event, full_price)
    residential, non_residential = (
        pp.property_purchase_uniforms(ids, kind)[0]
        for kind in pp.PROPERTY_PURCHASE_KINDS
    )
    # Each kind reads its own stream.
    assert not np.allclose(residential, non_residential)


def test_the_stage_is_deterministic() -> None:
    frame = _frame()
    first = pp.impute_property_purchases(frame, targets=_frame_targets())
    second = pp.impute_property_purchases(frame, targets=_frame_targets())
    columns = list(pp.PROPERTY_PURCHASES_OUTPUT_COLUMNS)
    pd.testing.assert_frame_equal(
        first.frame.table("household")[columns],
        second.frame.table("household")[columns],
    )


def test_the_stage_refuses_a_stored_output_or_a_missing_lineage() -> None:
    frame = _frame()
    stored = pp.impute_property_purchases(frame, targets=_frame_targets()).frame
    with pytest.raises(ValueError, match="already stored"):
        pp.impute_property_purchases(stored, targets=_frame_targets())
    household = frame.table("household").drop(columns="source_household_id")
    bare = uk_national_frame(
        person=frame.table("person"),
        benunit=frame.table("benunit"),
        household=household,
        time_period="2024",
        weight_kind=WeightKind.DESIGN,
        household_weights=np.asarray(frame.weights_for("household").values),
    )
    with pytest.raises(ValueError, match="source_household_id"):
        pp.impute_property_purchases(bare, targets=_frame_targets())
    # A null would drop out of a distinct count or count as one source.
    nulls = _frame()
    sources = nulls.table("household")["source_household_id"].astype("Int64")
    sources.iloc[0] = None
    nulls = nulls.with_columns("household", source_household_id=sources)
    with pytest.raises(ValueError, match="null"):
        pp.impute_property_purchases(nulls, targets=_frame_targets())


def _copies_frame():
    """Twelve London households, support copies of two sources, each with
    other residential stock to buy with."""

    n = 12
    ids = np.arange(1, n + 1, dtype="int64")
    household = pd.DataFrame(
        {
            "household_id": ids,
            "source_household_id": np.arange(n, dtype="int64") % 2,
            # One geographic clone, as geographic_expand writes it: the
            # node's surface declares the index (microcosm#1815).
            "household_clone_index": np.zeros(n, dtype="int64"),
            "region": pd.array(["LONDON"] * n, dtype="string"),
            "other_residential_property_value": np.full(n, 200_000.0),
            "non_residential_property_value": np.zeros(n),
            "tenure_type": pd.array(["OWNED_OUTRIGHT"] * n, dtype="string"),
            "main_residence_value": np.full(n, 300_000.0),
        }
    )
    return uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": ids,
                "person_household_id": ids,
                "person_benunit_id": ids,
                "age": np.full(n, 50, dtype="int64"),
                "is_household_head": np.ones(n, dtype=bool),
                # The node's shape anchor, the preceding stage's receipts.
                "property_rental_income": np.zeros(n),
            }
        ),
        # A context cell every graph node receives.
        benunit=pd.DataFrame({"benunit_id": ids, "frs_benunit_capital": np.zeros(n)}),
        household=household,
        time_period="2024",
        weight_kind=WeightKind.DESIGN,
        household_weights=np.ones(n),
    )


def _copies_targets() -> pp.UKPropertyPurchaseTargets:
    # Every copy buys: twelve transactions, at a value the stock carries.
    return pp.UKPropertyPurchaseTargets(
        additional_residential=_target(transactions=12.0, value=12 * 150_000.0),
        non_residential=None,
    )


def _graph_evidence(frame) -> dict:
    """The stage's receipt from the production node, run as a graph build runs it.

    The executor hands the kernel only the cells the node declares, so a
    column the stage reads but the node does not declare is missing here.
    """

    from microcosm.build.uk_runtime.graph import uk_spine_graph
    from microcosm.build.uk_runtime.graph_kernels import UKStageKernel
    from microcosm.graph.executor import _project_context
    from microcosm.graph.population import Population

    node = uk_spine_graph(source_mode="split").node("property_purchases")
    context = _project_context(
        node,
        Population.from_frame(frame, "property-purchases-input"),
        key="0" * 64,
        sources={},
        tolerances={},
        numerics={},
    )
    stage = load_country_spec("uk").sources.stage_map()["property_purchases"]
    transform = pp.UKPropertyPurchasesStageTransform(
        stage=stage, targets=_copies_targets()
    )
    UKStageKernel("property_purchases", transform).run(context)
    return transform.checkpoint_metadata()["evidence"]


def test_support_copies_band_on_their_sources_in_the_stage_and_the_node() -> None:
    # UKDS disclosure control: twelve purchasers past three rows, but two
    # sources, so the support reads "<3", in a direct call and through the
    # production node as a graph build runs it (it declares the lineage).
    frame = _copies_frame()
    direct = pp.impute_property_purchases(frame, targets=_copies_targets())
    for evidence in (direct.evidence(), _graph_evidence(frame)):
        kind = evidence["kinds"][0]
        assert kind["property_type"] == "additional_residential"
        assert kind["purchaser_support"] == "<3"
        assert kind["fitted_transactions"] == "<3"


@pytest.mark.parametrize("period", ["2023", "2030", "2024-25"])
def test_the_stage_refuses_a_frame_outside_the_mapped_period(period) -> None:
    # The 2024-25 Stamp Tax facts are mapped to build period 2024 only: an
    # earlier or a later year, or a fiscal-year label, is refused by name.
    with pytest.raises(ValueError, match="build period 2024"):
        pp.impute_property_purchases(
            _frame(time_period=period), targets=_frame_targets()
        )


def test_the_packaged_stage_carries_the_reviewed_operations_in_order() -> None:
    stages = {stage.stage: stage for stage in load_country_spec("uk").sources.stages}
    stage = stages["property_purchases"]
    # Closed world: the transform refuses any drift from the code's constants.
    pp.UKPropertyPurchasesStageTransform(stage=stage)
    order = list(stages)
    position = order.index("property_purchases")
    # After the uprating and the support copies, before any CGT clone.
    assert order.index("regional_property_uprating") < position
    assert order.index("high_value_home_support") < position
    assert order.index("property_components") < position
    assert position < order.index("cgt_support_split")


# --- the stage shares the columns it leaves unchanged ------------------------


def _purchases_frame():
    return with_receipts(with_platform_independent_floats(_frame()))


def _impute_purchases(frame):
    return pp.impute_property_purchases(frame, targets=_frame_targets()).frame


#: The stage's function. Its price scale is chosen from ``np.dot``, a BLAS
#: product, so its digest is recorded per machine.
_SHARING_STEPS = {
    "property_purchases.impute_property_purchases": SharingStep(
        run=_impute_purchases,
        source=_purchases_frame,
        digest=on_this_machine(
            "8aeaf3cdb5e6f820bce73716118f2f650ce54fc7df1ba83755f88309e95fb752"
        ),
        written_entities=("household",),
    ),
}


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_result_shares_the_columns_it_leaves_unchanged(step_name) -> None:
    check_result_shares_unchanged_columns(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_leaves_its_input_unchanged_and_carries_its_receipts(step_name) -> None:
    check_input_unchanged_and_receipts_carried(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_adds_columns_to_a_table_of_many_blocks_without_a_warning(
    step_name,
) -> None:
    check_no_fragmentation_warning(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_result_has_the_recorded_contents(step_name) -> None:
    check_recorded_contents(step_name, _SHARING_STEPS[step_name])
