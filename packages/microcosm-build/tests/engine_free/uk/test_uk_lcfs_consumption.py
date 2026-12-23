from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime.lcfs_consumption import (
    BUS_FARE_LCFS_CODES,
    LCFS_ACCOMM_MAP,
    LCFS_REGIONS,
    LCFS_TENURE_MAP,
    UK_LCFS_AGED_DONOR_COLUMNS,
    UK_LCFS_CONSUMPTION_PREDICTORS,
    UK_LCFS_CONSUMPTION_TARGET_COLUMNS,
    UKLCFSConsumptionResult,
    UKLCFSConsumptionStageTransform,
    assign_recipient_has_fuel,
    clean_lcfs_consumption_table,
    derive_energy_from_lcfs,
    impute_lcfs_consumption,
    recipient_predictors,
    support_clip_to_donor,
)
from microcosm.build.uk_runtime.national_frame import uk_national_frame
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
from test_support.microcosm_build.uk_donor_aging import column_factor_plan

#: About the UK's households, for synthetic frames the DESNZ energy level reads.
UK_HOUSEHOLDS = 28_500_000.0


def _energy_codes(n: int, **values) -> dict[str, np.ndarray]:
    """Every labelled LCFS energy code at zero, with the given ones set."""

    from microcosm.build.uk_runtime.lcfs_consumption import UK_LCFS_ENERGY_CODES

    codes = {code: np.zeros(n) for code in UK_LCFS_ENERGY_CODES if code != "p537"}
    codes.update({code: np.asarray(v, dtype=float) for code, v in values.items()})
    return codes


def _household() -> pd.DataFrame:
    base = {
        "case": [1, 2, 3, 4],
        "g018": [2, 1, 3, 1],
        "g019": [0, 1, 2, 0],
        "gorx": [7, 12, 10, 1],
        "a124": [0, 1, 2, 9],
        "p389p": [100.0, 200.0, 300.0, 400.0],
        "p344p": [150.0, 250.0, 350.0, 450.0],
        "cal_weight_annual": [1.5, 2.0, 2.5, 3.0],
        "a122": [4, 8, 5, 7],
        "a121": [4, 5, 6, 7],
        **_energy_codes(
            4,
            b231=[10.0, 0.0, 0.0, 0.0],
            b226=[4.0, 0.0, 0.0, 0.0],
            b227=[6.0, 0.0, 0.0, 0.0],
            b175=[0.0, 9.0, 0.0, 0.0],
            b178=[0.0, 1.0, 0.0, 0.0],
            b489=[0.0, 8.0, 0.0, 0.0],
            b170=[0.0, 5.0, 0.0, 0.0],
            b490=[0.0, 5.0, 0.0, 0.0],
            b1751=[0.0, 0.0, 7.0, 0.0],
            b017=[0.0, 0.0, 3.0, 0.0],
            b233=[0.0, 0.0, 0.0, 10.0],
        ),
        "p537": [10.0, 13.0, 10.0, 10.0],
    }
    for source in (
        "p601",
        "p602",
        "p603",
        "p604",
        "p605",
        "p606",
        "p607",
        "p608",
        "p609",
        "p610",
        "p611",
        "p612",
        "c72211",
        "c72212",
        *BUS_FARE_LCFS_CODES,
    ):
        base[source] = [1.0, 2.0, 3.0, 4.0]
    return pd.DataFrame(base)


def _person() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "case": [1, 1, 3],
            "p008p": [10.0, 5.0, 7.0],
            "p047p": [1.0, 2.0, 3.0],
            "p037p": [0.5, 0.0, 0.25],
            "p049p": [4.0, 5.0, 6.0],
        }
    )


def test_lcfs_donor_cleaning_arithmetic_and_lossy_maps() -> None:
    donor = clean_lcfs_consumption_table(_person(), _household())

    assert donor["region"].tolist() == [
        "LONDON",
        "NORTHERN_IRELAND",
        "WALES",
        "NORTH_EAST",
    ]
    assert LCFS_TENURE_MAP[4] == "RENT_PRIVATELY"
    assert LCFS_TENURE_MAP[8] == "RENT_PRIVATELY"
    assert LCFS_ACCOMM_MAP[4] == "FLAT"
    assert LCFS_ACCOMM_MAP[5] == "FLAT"
    assert donor["household_weight"].tolist() == [1500.0, 2000.0, 2500.0, 3000.0]
    # LCFS a124 is the vehicle-count predictor, clipped to the declared 0-5.
    assert donor["num_vehicles"].tolist() == [0, 1, 2, 5]
    assert "has_fuel_consumption" not in donor
    assert UK_LCFS_CONSUMPTION_PREDICTORS[-1] == "num_vehicles"
    assert "has_fuel_consumption" not in UK_LCFS_CONSUMPTION_PREDICTORS
    assert np.isclose(
        donor.loc[0, "employment_income"],
        (10.0 + 5.0) * (365.25 / 7),
    )
    assert donor.loc[1, "employment_income"] == 0.0
    assert np.isclose(donor.loc[0, "bus_fare_spending"], 3.0 * (365.25 / 7))


def test_lcfs_donor_income_predictors_read_gross_pay_and_all_self_employment() -> None:
    """Gross pay is p008p; self-employment sums main and subsidiary (microcosm#1717).

    The frame's predictors are gross employment income and self-employment
    profit: b303p (pay last time paid) and b3262p (the first subsidiary job's
    profit alone) put a donor's incomes on other concepts.
    """

    from microcosm.build.uk_runtime.lcfs_consumption import PERSON_LCFS_INCOME_CODES

    assert PERSON_LCFS_INCOME_CODES == {
        "employment_income": ("p008p",),
        "self_employment_income": ("p047p", "p037p"),
        "private_pension_income": ("p049p",),
    }
    weeks = 365.25 / 7
    donor = clean_lcfs_consumption_table(_person(), _household())
    assert np.isclose(donor.loc[0, "self_employment_income"], (1.0 + 2.0 + 0.5) * weeks)
    assert np.isclose(donor.loc[2, "self_employment_income"], (3.0 + 0.25) * weeks)
    assert np.isclose(donor.loc[2, "employment_income"], 7.0 * weeks)
    with pytest.raises(ValueError, match="p037p"):
        clean_lcfs_consumption_table(_person().drop(columns="p037p"), _household())


@pytest.mark.parametrize(
    ("column", "codes", "named"),
    [
        ("gorx", [7, 12, 13, 1], "13"),
        ("a122", [4, 8, 9, 7], "9"),
        ("a121", [4, 5, 6, 0], "0"),
        ("a122", [4, 8, " ", 7], "blank or non-numeric"),
    ],
)
def test_lcfs_donor_cleaning_refuses_unmapped_codes(column, codes, named) -> None:
    # microcosm#1164: a recoded survey year must stop the stage, not lose donors.
    household = _household()
    household[column] = codes

    with pytest.raises(ValueError, match=f"LCFS {column} has code") as raised:
        clean_lcfs_consumption_table(_person(), household)

    assert named in str(raised.value)
    # The refusal names codes, never a count of rows.
    assert "row" not in str(raised.value)


def test_mapped_lcfs_codes_names_every_unknown_code_once() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import mapped_lcfs_codes

    mapped = mapped_lcfs_codes(pd.Series([1, 12]), LCFS_REGIONS, column="gorx")
    assert mapped.tolist() == ["NORTH_EAST", "NORTHERN_IRELAND"]
    with pytest.raises(ValueError) as raised:
        mapped_lcfs_codes(
            pd.Series([14, 13, 13, None, "x"]), LCFS_REGIONS, column="gorx"
        )
    assert str(raised.value) == (
        "LCFS gorx has code(s) the stage does not map: 13, 14, blank or non-numeric."
    )


def test_stage_declares_the_unmapped_code_refusal() -> None:
    import dataclasses

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        require_refused_unmapped_codes,
    )

    stage = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    require_refused_unmapped_codes(stage)
    operations = tuple(
        dataclasses.replace(
            operation,
            parameters={
                key: value
                for key, value in operation.parameters.items()
                if key != "unmapped_codes"
            },
        )
        if operation.kind == "derive"
        else operation
        for operation in stage.operations
    )
    with pytest.raises(ValueError, match="unmapped_codes"):
        require_refused_unmapped_codes(
            dataclasses.replace(stage, operations=operations)
        )


TOBACCO_SHARE = "tobacco_share_of_alcohol_and_tobacco"
ON_TRADE_SHARE = "on_trade_alcohol_share_of_restaurants_and_hotels"
GAMBLING_SHARE = "gambling_stakes_share_of_recreation"
LOTTERY_SHARE = "national_lottery_share_of_gambling_stakes"
BETTING_SHARE = "betting_and_gaming_share_of_other_gambling_stakes"


def _excise_household() -> pd.DataFrame:
    """The four-donor tab with alcohol and tobacco lines (microcosm#1359).

    P602 and P611 are 1, 2, 3 and 4 a week. The first donor splits P602 a
    quarter tobacco and has half its P611 in drinks; the second's tobacco is a
    refund and its drinks pass P611 by three pence; the third has no lines
    under its P602; the fourth's P602 is all tobacco. The first stakes three
    quarters on the National Lottery and the rest on bingo, the second
    bets two thirds of its stakes and puts the rest on a society lottery, the
    third stakes nothing and the fourth only on the Irish Lottery.
    """

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_GAMBLING_STAKE_CODES,
        UK_LCFS_OFF_TRADE_ALCOHOL_CODES,
        UK_LCFS_ON_TRADE_ALCOHOL_CODES,
        UK_LCFS_TOBACCO_CODES,
    )

    household = _household()
    for code in (
        *UK_LCFS_OFF_TRADE_ALCOHOL_CODES,
        *UK_LCFS_TOBACCO_CODES,
        *UK_LCFS_ON_TRADE_ALCOHOL_CODES,
    ):
        household[code] = 0.0
    household["c22111"] = [0.25, -1.0, 0.0, 0.0]
    household["c22131"] = [0.0, 0.0, 0.0, 4.0]
    household["c21311"] = [0.75, 0.0, 0.0, 0.0]
    household["c21211"] = [0.0, 2.0, 0.0, 0.0]
    household["cb111i"] = [0.5, 0.0, 0.0, 0.0]
    household["cb111d"] = [0.0, 2.03, 0.0, 0.0]
    for code in UK_LCFS_GAMBLING_STAKE_CODES:
        household[code] = 0.0
    household["c94319"] = [0.5, 0.0, 0.0, 0.0]
    household["c94316"] = [0.25, 0.0, 0.0, 0.0]
    household["c94312"] = [0.25, 0.0, 0.0, 0.0]
    household["c94314"] = [0.0, 1.0, 0.0, 0.0]
    household["c94313"] = [0.0, 0.5, 0.0, 0.0]
    household["c94315"] = [0.0, 0.0, 0.0, 1.0]
    return household


def test_donor_excise_shares_read_the_diary_lines() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import UK_LCFS_EXCISE_SHARES

    donor = clean_lcfs_consumption_table(
        _person(), _excise_household(), shares=UK_LCFS_EXCISE_SHARES
    )

    # Refunds read as zero, a donor with no lines has no share, and the
    # drinks past P611's rounding are held at one.
    assert donor[TOBACCO_SHARE].tolist() == [0.25, 0.0, 0.0, 1.0]
    assert donor[ON_TRADE_SHARE].tolist() == [0.5, 1.0, 0.0, 0.0]
    # The stakes split by their own lines: the National Lottery's share of all
    # seven, then the betting and gaming share of the other five, which the
    # Irish-Lottery-only donor holds none of.
    assert donor[GAMBLING_SHARE].tolist() == [1.0, 0.75, 0.0, 0.25]
    assert donor[LOTTERY_SHARE].tolist() == [0.75, 0.0, 0.0, 0.0]
    assert donor[BETTING_SHARE].tolist() == pytest.approx([1.0, 2.0 / 3.0, 0.0, 0.0])
    # A ratio carries no price: aging the totals leaves the shares alone.
    uprated = clean_lcfs_consumption_table(
        _person(),
        _excise_household(),
        shares=UK_LCFS_EXCISE_SHARES,
        aging=column_factor_plan(
            UK_LCFS_AGED_DONOR_COLUMNS,
            {
                "alcohol_and_tobacco_consumption": 1.5,
                "restaurants_and_hotels_consumption": 0.5,
            },
        ),
    )
    shares = list(UK_LCFS_EXCISE_SHARES)
    pd.testing.assert_frame_equal(uprated[shares], donor[shares])
    receipt = donor.attrs["excise_shares"]
    tobacco = receipt[TOBACCO_SHARE]
    weights = np.array([1.5, 2.0, 2.5, 3.0])
    assert tobacco["share_of_denominator"] == pytest.approx(
        weights @ [0.25, 0.0, 0.0, 4.0] / (weights @ [1.0, 2.0, 0.0, 4.0])
    )
    assert tobacco["positive_share"] == pytest.approx((1.5 + 3.0) / weights.sum())
    # Two donors carry tobacco and one P602 sits beside its lines: bands, and
    # the withheld share, never the counts.
    assert tobacco["positive_support"] == "<3"
    assert tobacco["clipped_at_one"] == 0
    assert tobacco["total_beside_lines"] == "<3"
    on_trade = receipt[ON_TRADE_SHARE]
    assert on_trade["clipped_at_one"] == "<3"
    assert "total_beside_lines" not in on_trade
    # A share of the stakes has no published total to sit beside.
    lottery = receipt[LOTTERY_SHARE]
    assert lottery["total"] == "gambling_stakes"
    assert lottery["positive_support"] == "<3"
    assert "total_beside_lines" not in lottery
    assert receipt[BETTING_SHARE]["share_of_denominator"] == pytest.approx(
        (1.5 * 0.25 + 2.0 * 1.0) / (1.5 * 0.25 + 2.0 * 1.5 + 3.0 * 1.0)
    )
    # Undeclared, the donor carries no share and no receipt.
    plain = clean_lcfs_consumption_table(_person(), _excise_household())
    assert not set(UK_LCFS_EXCISE_SHARES) & set(plain.columns)
    assert "excise_shares" not in plain.attrs


def test_stage_draws_the_declared_excise_shares_after_its_spend_targets() -> None:
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_EXCISE_SHARES,
        lcfs_donor_shares,
        lcfs_draw_targets,
    )

    stage = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    shares = lcfs_donor_shares(stage)

    assert shares == dict(UK_LCFS_EXCISE_SHARES)
    assert lcfs_draw_targets(stage, shares) == (
        *UK_LCFS_CONSUMPTION_TARGET_COLUMNS,
        TOBACCO_SHARE,
        ON_TRADE_SHARE,
        GAMBLING_SHARE,
        LOTTERY_SHARE,
        BETTING_SHARE,
    )


def _with_operation(stage, kind: str, **changes):
    import dataclasses

    return dataclasses.replace(
        stage,
        operations=tuple(
            dataclasses.replace(
                operation, parameters={**operation.parameters, **changes}
            )
            if operation.kind == kind
            else operation
            for operation in stage.operations
        ),
    )


@pytest.mark.parametrize(
    "change", ["drop_share", "extra_share", "numerator", "denominator", "total"]
)
def test_excise_share_declaration_is_held_to_the_module(change) -> None:
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_EXCISE_SHARES,
        UK_LCFS_ON_TRADE_ALCOHOL_CODES,
        lcfs_donor_shares,
    )

    stage = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    declared = {
        name: {
            "total": total,
            "numerator": list(numerator),
            "denominator": list(denominator),
        }
        for name, (total, numerator, denominator) in UK_LCFS_EXCISE_SHARES.items()
    }
    if change == "drop_share":
        declared.pop(ON_TRADE_SHARE)
    elif change == "extra_share":
        declared["gambling_share_of_recreation"] = {
            "total": "recreation_consumption",
            "numerator": ["c94311"],
            "denominator": ["p609"],
        }
    elif change == "numerator":
        declared[TOBACCO_SHARE]["numerator"] = ["c22111"]
    elif change == "denominator":
        declared[ON_TRADE_SHARE]["denominator"] = list(UK_LCFS_ON_TRADE_ALCOHOL_CODES)
    else:
        declared[TOBACCO_SHARE]["total"] = "recreation_consumption"

    with pytest.raises(ValueError, match="declares shares"):
        lcfs_donor_shares(_with_operation(stage, "derive", shares=declared))


def test_draw_takes_the_spend_targets_before_the_shares() -> None:
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_DRAW_OPERATION,
        lcfs_donor_shares,
        lcfs_draw_targets,
    )

    stage = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    shares = lcfs_donor_shares(stage)
    reordered = _with_operation(
        stage,
        UK_LCFS_DRAW_OPERATION,
        targets=[*UK_LCFS_CONSUMPTION_TARGET_COLUMNS, ON_TRADE_SHARE, TOBACCO_SHARE],
    )
    with pytest.raises(ValueError, match="followed by the declared shares"):
        lcfs_draw_targets(reordered, shares)
    with pytest.raises(ValueError, match="spend targets first"):
        impute_lcfs_consumption(
            pd.DataFrame(),
            pd.DataFrame(),
            seed=0,
            n_estimators=2,
            record_ids=[],
            targets=(TOBACCO_SHARE, *UK_LCFS_CONSUMPTION_TARGET_COLUMNS),
        )


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"budget": ["food_and_non_alcoholic_beverages_consumption"]}, "budget"),
        ({"n_estimators": 0}, "n_estimators"),
        ({"n_estimators": True}, "n_estimators"),
    ],
)
def test_draw_declaration_is_held_to_the_module(change, match) -> None:
    """The budget is the twelve COICOP divisions, and each forest has trees."""

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_DRAW_OPERATION,
        _draw_n_estimators,
        lcfs_donor_shares,
        lcfs_draw_targets,
    )

    stage = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    changed = _with_operation(stage, UK_LCFS_DRAW_OPERATION, **change)
    with pytest.raises(ValueError, match=match):
        lcfs_draw_targets(changed, lcfs_donor_shares(stage))
        _draw_n_estimators(changed)
    assert _draw_n_estimators(stage) == 100


def test_appending_the_excise_shares_moves_no_spend_draw() -> None:
    """The draw with the shares draws the spend targets the draw without them did."""

    from microcosm.build.uk_runtime.lcfs_consumption import UK_LCFS_EXCISE_SHARES

    person, household = _synthetic_lcfs_donor()
    plain = clean_lcfs_consumption_table(person, household)
    donor = clean_lcfs_consumption_table(
        person, household, shares=UK_LCFS_EXCISE_SHARES
    )
    recipient = plain.iloc[:40].loc[:, list(UK_LCFS_CONSUMPTION_PREDICTORS)]
    ids = np.arange(1, 41)

    before = impute_lcfs_consumption(
        plain, recipient, seed=0, n_estimators=5, record_ids=ids
    )
    after = impute_lcfs_consumption(
        donor,
        recipient,
        seed=0,
        n_estimators=5,
        record_ids=ids,
        targets=(*UK_LCFS_CONSUMPTION_TARGET_COLUMNS, *UK_LCFS_EXCISE_SHARES),
    )

    pd.testing.assert_frame_equal(
        after.draws[list(UK_LCFS_CONSUMPTION_TARGET_COLUMNS)], before.draws
    )
    assert after.fit_weight_records == before.fit_weight_records
    shares = after.draws[list(UK_LCFS_EXCISE_SHARES)].to_numpy()
    assert ((shares >= 0.0) & (shares <= 1.0)).all()


def test_draw_scales_one_donors_spending_to_the_households_budget() -> None:
    """Every household takes one donor's mix, parts and shares, at its own budget.

    The divisions keep the donor's shares of its total and sum to the budget,
    each fuel, fare and energy part keeps the donor's share, and the excise
    shares are the donor's own (microcosm#1717).
    """

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_COICOP_DIVISION_COLUMNS,
        UK_LCFS_EXCISE_SHARES,
    )

    donor = clean_lcfs_consumption_table(
        *_synthetic_lcfs_donor(), shares=UK_LCFS_EXCISE_SHARES
    )
    recipient = donor.iloc[:30].loc[:, list(UK_LCFS_CONSUMPTION_PREDICTORS)]
    targets = (*UK_LCFS_CONSUMPTION_TARGET_COLUMNS, *UK_LCFS_EXCISE_SHARES)
    result = impute_lcfs_consumption(
        donor,
        recipient,
        seed=0,
        n_estimators=8,
        record_ids=np.arange(1, 31),
        targets=targets,
    )
    divisions = list(UK_LCFS_COICOP_DIVISION_COLUMNS)
    donor_spend = donor.loc[:, list(UK_LCFS_CONSUMPTION_TARGET_COLUMNS)].to_numpy()
    donor_total = donor.loc[:, divisions].to_numpy().sum(axis=1)
    for _, drawn in result.draws.iterrows():
        budget = float(drawn[divisions].sum())
        assert donor_total.min() <= budget <= donor_total.max()
        scaled = donor_spend * (budget / donor_total)[:, None]
        matches = np.flatnonzero(
            np.isclose(
                scaled, drawn[list(UK_LCFS_CONSUMPTION_TARGET_COLUMNS)].to_numpy()
            ).all(axis=1)
        )
        assert len(matches) >= 1
        mix_donor = donor.iloc[matches[0]]
        for share in UK_LCFS_EXCISE_SHARES:
            assert drawn[share] == pytest.approx(mix_donor[share])
    assert [record.fit_name for record in result.fit_weight_records] == [
        "uk_lcfs_2024_25_consumption:budget",
        "uk_lcfs_2024_25_consumption:mix",
    ]
    assert {record.weight_kind for record in result.fit_weight_records} == {"explicit"}


def test_draw_budgets_fall_between_the_donors_totals() -> None:
    """A budget is read between neighbouring donors' totals, so baskets differ.

    Households that share a mix donor still differ in level: few budgets equal
    a donor's own total (only those in a neighbourhood's half-weight tails),
    and few households share a basket, even three copies of every household,
    which share their neighbourhoods exactly.
    """

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_COICOP_DIVISION_COLUMNS,
    )

    donor = clean_lcfs_consumption_table(*_synthetic_lcfs_donor())
    recipient = pd.concat(
        [donor.loc[:, list(UK_LCFS_CONSUMPTION_PREDICTORS)]] * 3, ignore_index=True
    )
    drawn = impute_lcfs_consumption(
        donor,
        recipient,
        seed=0,
        n_estimators=20,
        record_ids=np.arange(1, len(recipient) + 1),
    ).draws
    divisions = list(UK_LCFS_COICOP_DIVISION_COLUMNS)
    budgets = drawn[divisions].sum(axis=1).to_numpy()
    donor_totals = donor.loc[:, divisions].to_numpy().sum(axis=1)
    on_a_donor_total = np.isin(np.round(budgets, 6), np.round(donor_totals, 6))
    assert on_a_donor_total.mean() < 0.15
    assert drawn.duplicated(keep=False).mean() < 0.05


def test_draw_keeps_every_basket_inside_the_donors_range() -> None:
    """The support clip after the draw has nothing to clip.

    Scaling a donor's basket to a household's budget can take a spend target
    past the donor survey's range. Those households are redrawn from the
    neighbours whose basket fits, nearly all at their own budget, and every
    household whose first basket fitted keeps it (microcosm#1717).
    """

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_COICOP_DIVISION_COLUMNS,
        UK_LCFS_DEFAULT_SUPPORT_CLIP_EXEMPT,
        support_clip_to_donor,
    )

    donor = clean_lcfs_consumption_table(*_synthetic_lcfs_donor())
    recipient = pd.concat(
        [donor.loc[:, list(UK_LCFS_CONSUMPTION_PREDICTORS)]] * 3, ignore_index=True
    )
    ids = np.arange(1, len(recipient) + 1)
    spend = list(UK_LCFS_CONSUMPTION_TARGET_COLUMNS)

    def draw(**kwargs):
        return impute_lcfs_consumption(
            donor, recipient, seed=0, n_estimators=8, record_ids=ids, **kwargs
        )

    unbounded, result = draw(support_exempt=set(spend)).draws, draw()
    kept = result.draws
    # The result names the households the range step touched, and no others.
    touched = ~(kept[spend] == unbounded[spend]).all(axis=1).to_numpy()
    assert result.redrawn.any()
    assert np.array_equal(touched, result.redrawn | result.moved_budget)
    assert result.mix_donors.shape == (len(recipient),)
    bounded = [c for c in spend if c not in UK_LCFS_DEFAULT_SUPPORT_CLIP_EXEMPT]
    lower, upper = donor[bounded].min(), donor[bounded].max()

    def outside(drawn: pd.DataFrame) -> pd.Series:
        return ((drawn[bounded] < lower) | (drawn[bounded] > upper)).any(axis=1)

    assert outside(unbounded).any()
    assert not outside(kept).any()
    receipt = support_clip_to_donor(
        kept, donor, exempt=set(UK_LCFS_DEFAULT_SUPPORT_CLIP_EXEMPT)
    ).receipt
    for column in bounded:
        assert receipt.columns[column]["clipped_low_rows"] == 0
        assert receipt.columns[column]["clipped_high_rows"] == 0
    unchanged = (kept == unbounded).all(axis=1)
    assert unchanged[~outside(unbounded)].all()
    divisions = list(UK_LCFS_COICOP_DIVISION_COLUMNS)
    same_budget = np.isclose(
        kept[divisions].sum(axis=1), unbounded[divisions].sum(axis=1), rtol=1e-12
    )
    assert same_budget[~unchanged].mean() > 0.9


def test_support_step_redraws_among_the_neighbours_that_fit() -> None:
    """A basket that leaves the range is redrawn among the neighbours that fit.

    Two bounded targets, ranged over four donors: food 10 to 90, clothing 10
    to 160. The first household's food-heavy donor at 150 takes food to 135,
    so it is redrawn and takes the clothing-heavy neighbour at its own budget.
    The second household's only neighbour fits no budget above 150, which it
    takes. The third household's basket fits and is kept.
    """

    from scipy import sparse

    from microcosm.build.uk_runtime.lcfs_consumption import _keep_baskets_in_support

    spend = np.array([[90.0, 10.0], [10.0, 90.0], [40.0, 160.0], [60.0, 40.0]])
    total = np.array([100.0, 100.0, 200.0, 100.0])
    neighbourhoods = sparse.csr_matrix(
        (
            [0.5, 0.5, 1.0, 1.0],
            ([0, 0, 1, 2], [0, 1, 3, 0]),
        ),
        shape=(3, 4),
    )
    chosen, budget = _keep_baskets_in_support(
        neighbourhoods,
        np.array([0, 3, 0]),
        np.array([150.0, 200.0, 100.0]),
        donor_spend=spend,
        donor_total=total,
        lower=spend.min(axis=0),
        upper=spend.max(axis=0),
        uniforms=np.array([0.1, 0.5, 0.9]),
    )
    assert chosen.tolist() == [1, 3, 0]
    assert budget == pytest.approx([150.0, 150.0, 100.0])


def test_decile_fit_sets_the_frames_spending_beside_the_donors_by_income() -> None:
    """Each survey ranked on its own equivalised income, shaped on deciles 4-7.

    The receipt of microcosm#1717: a frame equal to the donor sits at one in
    every decile, against the donor as surveyed and reweighted to the frame's
    mix alike; doubling the bottom decile's spending doubles its ratio and
    shape and moves no other decile; a frame resting on two source households
    is withheld everywhere.
    """

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_COICOP_DIVISION_COLUMNS,
        _modified_oecd_scale,
        decile_fit,
        income_tenths,
    )

    donor = clean_lcfs_consumption_table(*_synthetic_lcfs_donor())
    weights = donor["household_weight"].to_numpy(dtype=float)
    same = decile_fit(donor, donor, weights=weights, donor=donor, sources=None)
    assert [row["decile"] for row in same["deciles"]] == list(range(1, 11))
    assert same["reference_deciles"] == [4, 5, 6, 7]
    assert same["reweighting"]["margins"] == {
        "household_adult_count": "1, 2, 3+",
        "household_child_count": "0, 1, 2+",
        "num_vehicles": "0, 1, 2+",
        "tenure_type": "categories",
    }
    for row in [*same["deciles"], same["all"]]:
        assert "withheld" not in row
        assert row["total"]["ratio"] == pytest.approx(1.0)
        assert row["total"]["shape"] == pytest.approx(1.0)
        assert row["total"]["reweighted_ratio"] == pytest.approx(1.0)
        assert row["total"]["reweighted_shape"] == pytest.approx(1.0)
    assert all(row["reweighted_mix_met"] for row in same["deciles"])
    assert "reweighted_mix_met" not in same["all"]

    rank = income_tenths(
        donor["hbai_household_net_income"], _modified_oecd_scale(donor), weights
    )
    divisions = list(UK_LCFS_COICOP_DIVISION_COLUMNS)
    frame = donor.copy()
    frame.loc[rank == 1, divisions] *= 2.0
    doubled = decile_fit(frame, frame, weights=weights, donor=donor, sources=None)
    bottom = doubled["deciles"][0]
    assert bottom["total"]["shape"] == pytest.approx(2.0)
    assert bottom["total"]["reweighted_shape"] == pytest.approx(2.0)
    assert bottom["divisions"][divisions[0]]["ratio"] == pytest.approx(2.0)
    assert bottom["divisions"][divisions[0]]["reweighted_ratio"] == pytest.approx(2.0)
    for row in doubled["deciles"][1:]:
        assert row["total"]["shape"] == pytest.approx(1.0)
        assert row["total"]["reweighted_shape"] == pytest.approx(1.0)

    # The effective number of donors behind the mixes: one donor for the whole
    # bottom decile is withheld; elsewhere each household has its own.
    assert "effective_mix_donors" not in same["deciles"][1]
    assert "effective_mix_donors_by_region" not in same
    mixed = decile_fit(
        donor,
        donor,
        weights=weights,
        donor=donor,
        sources=None,
        mix_donors=np.where(rank == 1, 0, np.arange(len(donor))),
    )
    assert mixed["deciles"][0]["effective_mix_donors"] == "<3"
    second = weights[rank == 2]
    assert mixed["deciles"][1]["effective_mix_donors"] == pytest.approx(
        second.sum() ** 2 / np.square(second).sum()
    )
    regions = mixed["effective_mix_donors_by_region"]
    assert set(regions) == set(donor["region"].astype(str))
    for cells in regions.values():
        assert [cell["decile"] for cell in cells] == list(range(1, 11))
        for cell in cells:
            assert ("effective_mix_donors" in cell) == (
                cell["frame_support"] not in (0, "<3")
            )

    thin = decile_fit(
        frame.iloc[:40],
        frame.iloc[:40],
        weights=weights[:40],
        donor=donor,
        sources=np.repeat([1, 2], 20),
    )
    for row in [*thin["deciles"], thin["all"]]:
        assert row.get("withheld") is True
        assert "total" not in row


def test_decile_fit_sets_family_spending_beside_both_surveys() -> None:
    """Each survey's own decile profile over the published shape (microcosm#1717).

    A published table rising by £100 a week a decile has deciles 4 to 7 at a
    mean of £550, so decile 1's shape is 100/550; each survey's profile is its
    decile mean over its own deciles 4 to 7. A suppressed cell (Education)
    reads None throughout, and a table that is unavailable is carried as its
    reason with no per-decile figures.
    """

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_COICOP_DIVISION_COLUMNS,
        UK_LCFS_DIVISION_COICOP,
        _modified_oecd_scale,
        decile_fit,
        income_tenths,
    )

    donor = clean_lcfs_consumption_table(*_synthetic_lcfs_donor())
    weights = donor["household_weight"].to_numpy(dtype=float)
    groups = [
        "coicop_01_to_12",
        *(f"coicop_{code}" for code in UK_LCFS_DIVISION_COICOP.values()),
    ]

    def published_row(scale: float) -> dict[str, float | None]:
        row: dict[str, float | None] = dict.fromkeys(groups, 10.0 * scale)
        row["coicop_01_to_12"] = 100.0 * scale
        row["coicop_10"] = None
        return row

    table = {str(decile): published_row(decile) for decile in range(1, 11)}
    table["all"] = {**published_row(5.5), "coicop_10": 4.0}
    published = {"resource": "family.json", "unit": "gbp_per_week", "deciles": table}
    fit = decile_fit(
        donor, donor, weights=weights, donor=donor, sources=None, published=published
    )
    assert fit["published"] == {"resource": "family.json", "unit": "gbp_per_week"}

    rank = income_tenths(
        donor["hbai_household_net_income"], _modified_oecd_scale(donor), weights
    )
    totals = donor[list(UK_LCFS_COICOP_DIVISION_COLUMNS)].sum(axis=1).to_numpy()
    middle = np.isin(rank, (4, 5, 6, 7))
    profile = np.average(totals[rank == 1], weights=weights[rank == 1]) / np.average(
        totals[middle], weights=weights[middle]
    )
    bottom = fit["deciles"][0]["published"]
    assert bottom["total"]["weekly_mean"] == 100.0
    assert bottom["total"]["shape"] == pytest.approx(100.0 / 550.0)
    assert bottom["total"]["frame_over_published"] == pytest.approx(
        profile / (100.0 / 550.0)
    )
    assert bottom["total"]["donor_over_published"] == pytest.approx(
        profile / (100.0 / 550.0)
    )
    education = "education_consumption"
    assert bottom["divisions"][education] == {
        "weekly_mean": None,
        "shape": None,
        "frame_over_published": None,
        "donor_over_published": None,
    }
    assert fit["all"]["published"]["divisions"][education]["weekly_mean"] == 4.0
    assert fit["all"]["published"]["divisions"][education]["shape"] is None

    unavailable = {"resource": "family.json", "available": False, "reason": "no rows"}
    without = decile_fit(
        donor, donor, weights=weights, donor=donor, sources=None, published=unavailable
    )
    assert without["published"] == unavailable
    assert all("published" not in row for row in [*without["deciles"], without["all"]])


def test_family_spending_by_decile_reads_the_vendored_table() -> None:
    """The vendored Table 3.1E rows, ten deciles and all households (#1717).

    Education is suppressed in every decile, so it reads None there and has a
    figure for all households; every decile has the twelve divisions' total.
    """

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_ONS_FAMILY_SPENDING_DIVISIONS_TOTAL,
        family_spending_by_decile,
    )

    published = family_spending_by_decile()
    assert published["unit"] == "gbp_per_week"
    assert (published["period_type"], published["period_value"]) == (
        "fiscal_year",
        2024,
    )
    assert published["equivalence_scale"] == "updated_oecd_modified_2_adult_reference"
    deciles = published["deciles"]
    assert list(deciles) == [*(str(decile) for decile in range(1, 11)), "all"]
    totals = [
        deciles[str(d)][UK_ONS_FAMILY_SPENDING_DIVISIONS_TOTAL] for d in range(1, 11)
    ]
    assert all(total > 0 for total in totals)
    assert totals[-1] > totals[0]
    assert all(deciles[str(d)]["coicop_10"] is None for d in range(1, 11))
    assert deciles["all"]["coicop_10"] is not None


def test_budget_and_mix_receipt_reports_the_range_step() -> None:
    """The range step's two paths, each with its support band (microcosm#1717).

    Five households take a new donor and two another budget. The redrawn
    share is floored to the hundredth and given at the design weights; the
    two moved households' shares are withheld.
    """

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UKLCFSConsumptionImputationResult,
        budget_and_mix_receipt,
    )

    redrawn = np.zeros(100, dtype=bool)
    redrawn[:5] = True
    moved = np.zeros(100, dtype=bool)
    moved[50:52] = True
    weights = np.ones(100)
    weights[:5] = 3.0
    imputation = UKLCFSConsumptionImputationResult(
        pd.DataFrame(),
        (),
        mix_donors=np.arange(100),
        redrawn=redrawn,
        moved_budget=moved,
    )
    step = budget_and_mix_receipt(imputation, weights=weights, sources=None)[
        "range_step"
    ]
    assert step["redrawn"]["support"] == "3-9"
    assert step["redrawn"]["share"] == 0.05
    assert step["redrawn"]["weighted_share"] == pytest.approx(15.0 / 110.0)
    assert step["moved_budget"] == {
        "support": "<3",
        "share": "<3",
        "weighted_share": "<3",
    }
    assert (
        budget_and_mix_receipt(
            UKLCFSConsumptionImputationResult(pd.DataFrame(), ()),
            weights=weights,
            sources=None,
        )
        is None
    )


def test_decile_fit_reweights_the_donor_to_the_frames_household_mix() -> None:
    """The reweighted shape sees the draw, not the two surveys' mixes.

    Households come in pairs that share an income, a composition and a
    tenure: one without a car, one with a car spending half as much again.
    The frame is the donor with the bottom decile's car households weighted
    up (each pair's weight kept, so no household changes decile). Its spending
    is what the donor's households like its own spend, so the bottom decile
    runs 12% over the donor as surveyed and sits on the reweighted donor.
    """

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_COICOP_DIVISION_COLUMNS,
        _modified_oecd_scale,
        decile_fit,
        income_tenths,
    )

    rng = np.random.default_rng(1717)
    pairs = 400
    income = np.repeat(rng.lognormal(10.0, 0.5, pairs), 2)
    table = pd.DataFrame(
        {
            "hbai_household_net_income": income,
            "household_adult_count": np.repeat(rng.integers(1, 4, pairs), 2),
            "household_child_count": np.repeat(rng.integers(0, 3, pairs), 2),
            "tenure_type": np.repeat(
                rng.choice(
                    ["OWNED_OUTRIGHT", "OWNED_WITH_MORTGAGE", "RENT_PRIVATELY"], pairs
                ),
                2,
            ),
            "num_vehicles": np.tile([0, 1], pairs),
            "household_weight": np.repeat(rng.uniform(50.0, 150.0, pairs), 2),
        }
    )
    spend = 0.6 * income * np.where(table["num_vehicles"] == 1, 1.5, 1.0)
    for column in UK_LCFS_COICOP_DIVISION_COLUMNS:
        table[column] = spend / len(UK_LCFS_COICOP_DIVISION_COLUMNS)
    donor_weights = table["household_weight"].to_numpy(dtype=float)
    rank = income_tenths(income, _modified_oecd_scale(table), donor_weights)
    car = table["num_vehicles"].to_numpy() == 1
    frame_weights = donor_weights * np.where(rank == 1, np.where(car, 1.6, 0.4), 1.0)

    fit = decile_fit(table, table, weights=frame_weights, donor=table, sources=None)
    bottom = fit["deciles"][0]
    assert bottom["total"]["ratio"] == pytest.approx(1.12)
    assert bottom["total"]["shape"] == pytest.approx(1.12)
    assert bottom["total"]["reweighted_ratio"] == pytest.approx(1.0)
    assert bottom["total"]["reweighted_shape"] == pytest.approx(1.0)
    assert bottom["reweighted_mix_met"] is True
    for row in fit["deciles"][1:]:
        assert row["total"]["shape"] == pytest.approx(1.0)
        assert row["total"]["reweighted_shape"] == pytest.approx(1.0)
    assert fit["all"]["total"]["ratio"] > 1.0
    assert fit["all"]["total"]["reweighted_ratio"] == pytest.approx(1.0)


def test_reweighting_to_the_frames_mix_joins_sparse_categories_and_bounds_factors() -> (
    None
):
    """The reweighting's three guards (microcosm#1717).

    A donor category the frame lacks gets no weight; a category under three
    donor households joins the band below it, so no reweighted figure turns
    on one or two households; and no factor leaves a fifth to five, so a mix
    the donor cannot reach is reported as not met.
    """

    from microcosm.build.uk_runtime.lcfs_consumption import reweighted_to_frame_mix

    def mix(size: int, **columns: list) -> dict[str, np.ndarray]:
        return {
            "household_adult_count": np.ones(size, dtype=int),
            "household_child_count": np.zeros(size, dtype=int),
            "num_vehicles": np.zeros(size, dtype=int),
            "tenure_type": np.array(["OWNED_OUTRIGHT"] * size),
            **{name: np.asarray(values) for name, values in columns.items()},
        }

    absent, met = reweighted_to_frame_mix(
        mix(10, tenure_type=["OWNED_OUTRIGHT"] * 5 + ["RENT_PRIVATELY"] * 5),
        np.ones(10),
        mix(4),
        np.ones(4),
    )
    assert met is True
    assert absent.tolist() == pytest.approx([2.0] * 5 + [0.0] * 5)

    adults = np.array([1] * 5 + [2] * 5 + [3] * 2)
    joined, met = reweighted_to_frame_mix(
        mix(12, household_adult_count=adults),
        np.ones(12),
        mix(8, household_adult_count=[1] * 2 + [3] * 6),
        np.ones(8),
    )
    assert met is True
    assert joined[adults == 1] == pytest.approx([0.6] * 5)
    assert joined[adults > 1] == pytest.approx([9.0 / 7.0] * 7)

    bounded, met = reweighted_to_frame_mix(
        mix(20, tenure_type=["OWNED_OUTRIGHT"] * 10 + ["RENT_PRIVATELY"] * 10),
        np.ones(20),
        mix(100, tenure_type=["OWNED_OUTRIGHT"] + ["RENT_PRIVATELY"] * 99),
        np.ones(100),
    )
    assert met is False
    assert bool(np.all((bounded >= 0.2 - 1e-12) & (bounded <= 5.0 + 1e-12)))


def test_excise_spending_splits_each_drawn_total() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import excise_spending

    draws = pd.DataFrame(
        {
            "alcohol_and_tobacco_consumption": [100.0, 50.0, 0.0],
            "restaurants_and_hotels_consumption": [200.0, 0.0, 30.0],
            "recreation_consumption": [400.0, 80.0, 0.0],
            TOBACCO_SHARE: [0.25, 1.0, 0.4],
            ON_TRADE_SHARE: [0.1, 0.5, 1.0],
            GAMBLING_SHARE: [0.05, 0.0, 0.3],
            LOTTERY_SHARE: [0.25, 1.0, 0.5],
            BETTING_SHARE: [0.6, 0.2, 1.0],
        }
    )

    spending = excise_spending(draws)

    assert spending["tobacco_spending"].tolist() == [25.0, 50.0, 0.0]
    assert spending["off_trade_alcohol_spending"].tolist() == [75.0, 0.0, 0.0]
    assert spending["on_trade_alcohol_spending"].tolist() == [20.0, 0.0, 30.0]
    assert spending["gambling_stakes"].tolist() == [20.0, 0.0, 0.0]
    # The stakes split in turn: the National Lottery's share, then the betting
    # and gaming share of the rest, which leaves the society and Irish
    # lotteries the remainder.
    assert spending["national_lottery_stakes"].tolist() == [5.0, 0.0, 0.0]
    assert spending["other_gambling_stakes"].tolist() == [15.0, 0.0, 0.0]
    assert spending["betting_and_gaming_stakes"].tolist() == [9.0, 0.0, 0.0]
    np.testing.assert_allclose(
        spending["tobacco_spending"] + spending["off_trade_alcohol_spending"],
        draws["alcohol_and_tobacco_consumption"],
    )
    np.testing.assert_allclose(
        spending["national_lottery_stakes"] + spending["other_gambling_stakes"],
        spending["gambling_stakes"],
    )


def test_clip_holds_drawn_shares_to_the_unit_interval() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_EXCISE_SHARES,
        clip_excise_shares,
    )

    draws = pd.DataFrame(
        {
            TOBACCO_SHARE: [0.2, 1.2, -0.1],
            ON_TRADE_SHARE: [0.5] * 3,
            GAMBLING_SHARE: [0.1] * 3,
            LOTTERY_SHARE: [0.4] * 3,
            BETTING_SHARE: [1.0] * 3,
        }
    )

    held, outside = clip_excise_shares(draws, UK_LCFS_EXCISE_SHARES)

    assert held[TOBACCO_SHARE].tolist() == [0.2, 1.0, 0.0]
    assert held[ON_TRADE_SHARE].tolist() == [0.5] * 3
    assert outside == {
        TOBACCO_SHARE: "<3",
        ON_TRADE_SHARE: 0,
        GAMBLING_SHARE: 0,
        LOTTERY_SHARE: 0,
        BETTING_SHARE: 0,
    }


def test_clip_counts_held_draws_in_source_households_at_any_k() -> None:
    """The draws the clip holds count by source household over every clone:
    one household's draw held in three clones reads as in one, where a count
    of rows would leave the small cell (microcosm#931)."""

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_EXCISE_SHARES,
        clip_excise_shares,
    )

    draws = pd.DataFrame(
        {
            TOBACCO_SHARE: [0.2, 1.2, 0.3, 0.4],
            ON_TRADE_SHARE: [0.5] * 4,
            GAMBLING_SHARE: [0.1] * 4,
            LOTTERY_SHARE: [0.4] * 4,
            BETTING_SHARE: [1.0] * 4,
        }
    )
    sources = np.arange(4)
    outside = {
        clones: clip_excise_shares(
            pd.concat([draws] * clones, ignore_index=True),
            UK_LCFS_EXCISE_SHARES,
            sources=np.tile(sources, clones),
        )[1]
        for clones in (1, 3)
    }
    assert outside[3] == outside[1]
    assert outside[3][TOBACCO_SHARE] == "<3"


def test_energy_split_sums_each_fuels_labelled_parts() -> None:
    # microcosm#1164: b226 is the gas component of a combined bill and b227 the
    # electricity one; b489 is the electricity account less its rebate (b175
    # less b178), b490 the gas one (b170 less b173); b1751 the electricity
    # prepayment meter.
    split = derive_energy_from_lcfs(_household())

    electricity = split["electricity_consumption"].to_numpy()
    gas = split["gas_consumption"].to_numpy()
    np.testing.assert_allclose(electricity[:3], [6.0, 8.0, 7.0])
    np.testing.assert_allclose(gas[:3], [4.0, 5.0, 0.0])
    # The unsplit combined key/meter payment takes the dual-fuel mean share.
    mean_share = np.mean([6.0 / 10.0, 8.0 / 13.0])
    np.testing.assert_allclose(electricity[3], 10.0 * mean_share)
    np.testing.assert_allclose(gas[3], 10.0 * (1.0 - mean_share))
    # Oil is neither: it stays in the housing total.
    np.testing.assert_allclose(split["lcfs_other_fuels"], [0.0, 0.0, 3.0, 0.0])


def test_energy_split_shares_an_unsplit_payment_by_the_households_own_split() -> None:
    household = _household()
    # A combined bill only partly split: 2 of electricity and 2 of gas are
    # known, 6 are not, and go 50:50.
    household.loc[0, ["b231", "b227", "b226"]] = [10.0, 2.0, 2.0]

    split = derive_energy_from_lcfs(household)

    assert split.loc[0, "electricity_consumption"] == pytest.approx(5.0)
    assert split.loc[0, "gas_consumption"] == pytest.approx(5.0)


def test_energy_split_gives_a_combined_payment_both_fuels() -> None:
    # Vahid's review of microcosm#1260: a combined key/meter payment means the
    # household pays for both fuels, so a diary top-up coded to electricity
    # alone does not make the whole payment electricity; the unsplit payment
    # takes the dual-fuel mean share, not the household's own share of 1.
    household = _household()
    household.loc[3, "c45114"] = 1.0

    split = derive_energy_from_lcfs(household)

    mean_share = np.mean([6.0 / 10.0, 8.0 / 13.0])
    assert split.loc[3, "electricity_consumption"] == pytest.approx(
        1.0 + 10.0 * mean_share
    )
    assert split.loc[3, "gas_consumption"] == pytest.approx(10.0 * (1.0 - mean_share))


def test_energy_split_nets_the_combined_bill_rebate() -> None:
    # b174 is the combined gas-and-electricity rebate (Volume F Part 2 row 286):
    # an unsplit combined bill of 10 with a rebate of 2 leaves 8 to share.
    household = _household()
    household.loc[0, ["b231", "b226", "b227", "b174"]] = [10.0, 0.0, 0.0, 2.0]

    split = derive_energy_from_lcfs(household)

    total = split.loc[0, "electricity_consumption"] + split.loc[0, "gas_consumption"]
    assert total == pytest.approx(8.0)


def test_energy_split_refuses_an_account_that_is_not_payment_less_rebate() -> None:
    # The donor must show b489 = b175 - b178 for nearly every account payer:
    # a rebate stored with the other sign, or a moved label, breaks it.
    household = _household()
    household.loc[1, "b489"] = 10.0  # b175 + b178, not b175 - b178

    with pytest.raises(ValueError, match="electricity account less rebate"):
        derive_energy_from_lcfs(household)


def test_energy_split_refuses_a_donor_with_no_dual_fuel_household() -> None:
    household = _household()
    household.loc[1, ["b170", "b490"]] = [0.0, 0.0]
    household.loc[0, "b226"] = 0.0

    with pytest.raises(ValueError, match="pays for both electricity and gas"):
        derive_energy_from_lcfs(household)


def test_energy_split_reads_negative_payments_as_zero() -> None:
    household = _household()
    # A refund larger than the account, and a negative meter payment.
    household.loc[1, ["b175", "b178", "b489"]] = [2.0, 5.0, -3.0]
    household.loc[2, "b1751"] = -4.0

    split = derive_energy_from_lcfs(household)

    assert split.loc[1, "electricity_consumption"] == 0.0
    assert split.loc[1, "gas_consumption"] == pytest.approx(5.0)
    assert split.loc[2, "electricity_consumption"] == 0.0
    assert (split[["electricity_consumption", "gas_consumption"]] >= 0).all().all()


def test_energy_split_refuses_a_missing_labelled_code() -> None:
    with pytest.raises(ValueError, match="b2332"):
        derive_energy_from_lcfs(_household().drop(columns="b2332"))


def test_donor_records_its_fuel_light_and_power_split() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_ENERGY_SPLIT_RECEIPT,
    )

    donor = clean_lcfs_consumption_table(_person(), _household())
    receipt = donor.attrs[UK_LCFS_ENERGY_SPLIT_RECEIPT]
    weights = np.array([1.5, 2.0, 2.5, 3.0]) * 1_000 * (365.25 / 7)
    mean_share = np.mean([6.0 / 10.0, 8.0 / 13.0])
    electricity = np.array([6.0, 8.0, 7.0, 10.0 * mean_share])
    assert receipt["electricity"] == pytest.approx(float(weights @ electricity))
    assert receipt["other_fuels"] == pytest.approx(float(weights[2] * 3.0))
    assert receipt["fuel_light_and_power"] == pytest.approx(
        float(weights @ np.array([10.0, 13.0, 10.0, 10.0]))
    )
    # The labelled parts reach the whole of p537 on this donor.
    assert receipt["parts_over_fuel_light_and_power"] == pytest.approx(1.0)
    assert receipt["clipping_over_fuel_light_and_power"] == pytest.approx(0.0)
    assert receipt["unclipped_over_fuel_light_and_power"] == pytest.approx(1.0)
    assert receipt["share_of_donors_whose_unclipped_parts_differ_from_p537"] == {
        "by_over_a_penny_a_week": 0.0,
        "by_over_50p_a_week": 0.0,
    }
    assert receipt["account_identity_shares"] == {"electricity": 1.0, "gas": 1.0}


def test_split_receipt_separates_refunds_read_as_zero_from_other_gaps() -> None:
    # Vahid's review of microcosm#1260: how much of the parts' excess over p537
    # is refunds read as zero, and how many donors differ from p537 otherwise.
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_ENERGY_SPLIT_RECEIPT,
    )

    household = _household()
    household.loc[2, "b1751"] = -4.0  # a meter refund, read as zero
    household.loc[0, "p537"] = 10.3  # p537 30p a week above the parts

    receipt = clean_lcfs_consumption_table(_person(), household).attrs[
        UK_LCFS_ENERGY_SPLIT_RECEIPT
    ]

    weights = np.array([1.5, 2.0, 2.5, 3.0]) * 1_000 * (365.25 / 7)
    p537 = np.array([10.3, 13.0, 10.0, 10.0])
    unclipped = np.array([10.0, 13.0, -4.0 + 3.0, 10.0])
    assert receipt["clipping_over_fuel_light_and_power"] == pytest.approx(
        float(weights[2] * 4.0 / (weights @ p537))
    )
    assert receipt["unclipped_over_fuel_light_and_power"] == pytest.approx(
        float(weights @ unclipped / (weights @ p537))
    )
    # Two donors differ: a small cell, so no share.
    assert receipt["share_of_donors_whose_unclipped_parts_differ_from_p537"] == {
        "by_over_a_penny_a_week": "<3",
        "by_over_50p_a_week": "<3",
    }


def test_split_receipt_shares_differing_donors_by_threshold() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import (
        donor_energy_split_receipt,
    )

    household = pd.concat([_household()] * 5, ignore_index=True)
    household.loc[:11, "p537"] += 1.0  # twelve donors a pound a week off
    household.loc[12:13, "p537"] += 0.2  # two only 20p off
    split = derive_energy_from_lcfs(household)
    split["household_weight"] = split["cal_weight_annual"]

    receipt = donor_energy_split_receipt(split)

    weight = household["cal_weight_annual"].to_numpy()
    assert receipt["share_of_donors_whose_unclipped_parts_differ_from_p537"] == {
        "by_over_a_penny_a_week": pytest.approx(weight[:14].sum() / weight.sum()),
        "by_over_50p_a_week": pytest.approx(weight[:12].sum() / weight.sum()),
    }


def test_split_receipt_floors_the_account_identity_shares() -> None:
    # An exact unweighted share gives back its counts: the receipt floors it.
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_ACCOUNT_IDENTITY_RECEIPT,
    )

    household = pd.concat([_household()] * 40, ignore_index=True)
    # One electricity account payer in forty whose b489 is not b175 - b178.
    household.loc[1, "b489"] = 9.0

    split = derive_energy_from_lcfs(household)

    assert split.attrs[UK_LCFS_ACCOUNT_IDENTITY_RECEIPT] == {
        "electricity": 0.97,
        "gas": 1.0,
    }


def test_recipient_has_fuel_is_conditioned_on_vehicle_count_and_deterministic() -> None:
    frame = uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": [1, 2],
                "person_benunit_id": [1, 2],
                "person_household_id": [10, 20],
            }
        ),
        benunit=pd.DataFrame({"benunit_id": [1, 2]}),
        household=pd.DataFrame(
            {
                "household_id": [10, 20],
                "household_weight": [1.0, 1.0],
                "num_vehicles": [0, 2],
            }
        ),
        time_period="2023",
    )

    first = assign_recipient_has_fuel(frame, rate=1.0, seed=0)
    second = assign_recipient_has_fuel(frame, rate=1.0, seed=0)

    assert first.tolist() == [False, True]
    assert second.tolist() == first.tolist()


def test_fuel_flag_draws_each_vehicle_at_the_zero_emission_share() -> None:
    """microcosm#1278: a household with n vehicles buys fuel unless all n are
    zero-emission, so it is flagged at 1 - (1 - rate) ** n against its keyed
    uniform; one-vehicle households keep the draw of the per-household rule."""

    from microcosm.build.stochastic_assignment import stable_identity_uniforms

    ids = np.arange(1, 4_001)
    vehicles = np.tile([0, 1, 2, 3], 1_000)
    frame = uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": ids,
                "person_benunit_id": ids,
                "person_household_id": ids,
            }
        ),
        benunit=pd.DataFrame({"benunit_id": ids}),
        household=pd.DataFrame(
            {
                "household_id": ids,
                "household_weight": np.ones(len(ids)),
                "num_vehicles": vehicles,
            }
        ),
        time_period="2023",
    )
    rate = 0.6
    flagged = assign_recipient_has_fuel(frame, rate=rate, seed=0)
    draws = stable_identity_uniforms(ids, seed=0, salt="lcfs_has_fuel_consumption")
    expected = (vehicles > 0) & (draws < 1.0 - (1.0 - rate) ** vehicles)
    assert flagged.tolist() == expected.tolist()
    assert not flagged[vehicles == 0].any()
    # One vehicle: exactly the old per-household draw at the rate.
    one = vehicles == 1
    assert flagged[one].tolist() == (draws[one] < rate).tolist()
    # More vehicles, more fuel buyers: about 1 - 0.4 ** n of each group.
    for n in (1, 2, 3):
        share = flagged[vehicles == n].mean()
        assert share == pytest.approx(1.0 - (1.0 - rate) ** n, abs=0.05)
    with pytest.raises(ValueError, match="fuel-buyer share"):
        assign_recipient_has_fuel(frame, rate=0.0, seed=0)


def test_negative_donor_consumption_is_floored_with_a_receipt() -> None:
    """microcosm#1063 c9: a diary spend netting refunds below zero is raised to
    the declared floor before the clip ranges and the imputation see it."""
    from microcosm.build.uk_runtime.lcfs_consumption import (
        CONSUMPTION_VARIABLE_RENAMES,
        UK_LCFS_DONOR_FLOORED_COLUMNS,
        floor_negative_donor_consumption,
    )

    # The bus fares, summed from three diary lines, are floored too.
    columns = list(UK_LCFS_DONOR_FLOORED_COLUMNS)
    assert columns == [*CONSUMPTION_VARIABLE_RENAMES.values(), "bus_fare_spending"]
    donor = pd.DataFrame({column: [10.0, 20.0, 30.0] for column in columns})
    donor.loc[1, "housing_water_and_electricity_consumption"] = -50.0
    donor.loc[2, "housing_water_and_electricity_consumption"] = -1.0
    donor.loc[0, "bus_fare_spending"] = -2.0
    raised = {"housing_water_and_electricity_consumption", "bus_fare_spending"}

    floored, receipt = floor_negative_donor_consumption(donor)

    assert floored["housing_water_and_electricity_consumption"].tolist() == [
        10.0,
        0.0,
        0.0,
    ]
    assert floored["bus_fare_spending"].tolist() == [0.0, 20.0, 30.0]
    for column in columns:
        if column not in raised:
            assert floored[column].tolist() == [10.0, 20.0, 30.0]
    assert receipt["floor"] == 0.0
    # Counts of rows picked out by a negative spend are banded (microcosm#1164):
    # three rows in all, two of housing and one of bus fares.
    assert receipt["rows_raised"] == "3-9"
    assert receipt["remaining_negative_rows"] == 0
    housing = receipt["columns"]["housing_water_and_electricity_consumption"]
    # Counts only: no donor value or statistic of the raised rows.
    assert housing == {"rows_raised": "<3"}
    assert receipt["columns"]["bus_fare_spending"] == {"rows_raised": "<3"}
    assert receipt["columns"]["food_and_non_alcoholic_beverages_consumption"] == {
        "rows_raised": 0
    }
    with pytest.raises(ValueError, match="missing consumption column"):
        floor_negative_donor_consumption(donor.drop(columns=[columns[0]]))
    with pytest.raises(ValueError, match="bus_fare_spending"):
        floor_negative_donor_consumption(donor.drop(columns=["bus_fare_spending"]))


def test_support_clip_exempts_raked_energy_columns() -> None:
    donor = pd.DataFrame(
        {column: [1.0, 5.0] for column in UK_LCFS_CONSUMPTION_TARGET_COLUMNS}
    )
    draws = pd.DataFrame(
        {column: [0.0, 10.0] for column in UK_LCFS_CONSUMPTION_TARGET_COLUMNS}
    )

    clip_result = support_clip_to_donor(
        draws,
        donor,
        exempt={
            "electricity_consumption",
            "gas_consumption",
            "domestic_energy_consumption",
        },
    )
    clipped = clip_result.clipped

    assert clipped["food_and_non_alcoholic_beverages_consumption"].tolist() == [
        1.0,
        5.0,
    ]
    assert clipped["electricity_consumption"].tolist() == [0.0, 10.0]
    receipt = clip_result.receipt.evidence()["columns"]
    assert receipt["food_and_non_alcoholic_beverages_consumption"] == {
        "donor_min": 1.0,
        "donor_max": 5.0,
        "clipped_low_rows": 1,
        "clipped_high_rows": 1,
        "rows_considered": 2,
    }
    assert receipt["electricity_consumption"] == {
        "exempt": True,
        "rows_considered": 2,
    }
    assert receipt["gas_consumption"] == {
        "exempt": True,
        "rows_considered": 2,
    }
    assert receipt["domestic_energy_consumption"] == {
        "exempt": True,
        "rows_considered": 2,
    }
    transform = UKLCFSConsumptionStageTransform(stage=object(), engine=object())
    transform.last_result = UKLCFSConsumptionResult(
        frame=object(),
        support_clip=clip_result.receipt,
    )
    assert transform.checkpoint_metadata()["evidence"] == {
        "stage": "lcfs_consumption",
        "support_clip": clip_result.receipt.evidence(),
    }


def test_declared_vehicle_count_mapping_and_clip_lockstep_with_the_module() -> None:
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        HOUSEHOLD_LCFS_RENAMES,
        UK_LCFS_VEHICLE_COUNT_RANGE,
    )

    stage = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    derive = stage.operations[0]
    assert derive.kind == "derive"
    assert derive.parameters["mappings"] == {"num_vehicles": "a124"}
    assert HOUSEHOLD_LCFS_RENAMES["a124"] == "num_vehicles"
    assert tuple(derive.parameters["clip"]["num_vehicles"]) == (
        UK_LCFS_VEHICLE_COUNT_RANGE
    )
    assert {artifact["role"] for artifact in stage.artifacts} >= {
        "road_fuel_anchors",
        "licensed_cars_fuel_type",
    }
    assert not any(
        artifact["role"] == "was_bridge_donor" for artifact in stage.artifacts
    )


def test_ice_share_comes_from_the_vendored_veh1103_stock() -> None:
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        ice_share_from_licensed_cars,
        lcfs_ice_share,
    )
    from microcosm.build.uk_runtime.ledger_fact_vendoring import vendored_rows

    stage = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    rate, receipt = lcfs_ice_share(stage)

    def licensed(fuel_type: str) -> float:
        rows = vendored_rows(
            "licensed_cars_fuel_type.json",
            period_type="calendar_year",
            period_value=2024,
            geography_id="K03000001",
            dimensions={"fuel_type": fuel_type},
        )
        assert len(rows) == 1
        return float(rows[0]["value"])

    expected = 1.0 - (
        licensed("battery_electric") + licensed("fuel_cell_electric")
    ) / licensed("all")
    assert rate == expected
    assert 0.95 < rate < 0.97
    # Since microcosm#1095 B3 (J2) the declared rule grades the share by income.
    assert receipt["rule"] == "per_car_zero_emission_share_by_income_quintile"
    assert receipt["period_value"] == 2024
    assert receipt["geography_id"] == "K03000001"
    assert set(receipt["zero_emission_licensed_cars"]) == {
        "battery_electric",
        "fuel_cell_electric",
    }
    assert receipt["licensed_cars"] == licensed("all")
    assert len(receipt["source_record_ids"]) == 3

    declared = {
        op.kind: dict(op.parameters)
        for op in stage.operations
        if op.kind == "assign_binary_from_rate"
    }["assign_binary_from_rate"]
    foreign = {**declared, "rate_resource": "need_energy_facts.json"}
    with pytest.raises(ValueError, match="licensed_cars_fuel_type.json"):
        ice_share_from_licensed_cars(foreign)
    with pytest.raises(ValueError, match="rate_rule"):
        ice_share_from_licensed_cars({**declared, "rate_rule": "share"})
    with pytest.raises(ValueError, match="zero_emission_fuel_types"):
        ice_share_from_licensed_cars({**declared, "zero_emission_fuel_types": []})
    with pytest.raises(ValueError, match="expected one"):
        ice_share_from_licensed_cars({**declared, "period_value": 1999})


def test_recipient_need_band_income_is_hbai_gross_income() -> None:
    # microcosm#1164: the donor bands on gross p344p, so the recipient bands on
    # its HBAI net income with the engine's HBAI deductions added back, neither
    # the (lower) net income nor the engine's household_gross_income, which
    # counts capital gains and in-kind NHS and education spending.
    from types import SimpleNamespace

    from microcosm.build.uk_runtime.household_income import (
        UK_HBAI_GROSS_INCOME_DEDUCTIONS,
    )
    from microcosm.build.uk_runtime.lcfs_consumption import recipient_predictors

    class _Engine:
        def materialize(self, frame, variables, period):
            assert "household_gross_income" not in variables
            assert set(UK_HBAI_GROSS_INCOME_DEDUCTIONS) <= set(variables)
            values = {
                "hbai_household_net_income_before_reset_to_zero": np.array(
                    [20_000.0, 50_000.0]
                ),
                "income_tax": np.array([3_000.0, 20_000.0]),
                "council_tax": np.array([1_500.0, 2_500.0]),
                "national_insurance": np.array([500.0, 7_500.0]),
            }
            return {name: values.get(name, np.array([0.0, 0.0])) for name in variables}

        def variable_metadata(self, name):
            return SimpleNamespace(entity="household")

    frame = uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": [1, 2],
                "person_benunit_id": [1, 2],
                "person_household_id": [10, 20],
                "age": [40.0, 70.0],
            }
        ),
        benunit=pd.DataFrame({"benunit_id": [1, 2]}),
        household=pd.DataFrame(
            {
                "household_id": [10, 20],
                "household_weight": [1.0, 1.0],
                "num_vehicles": [1, 0],
            }
        ),
        time_period="2024",
    )

    predictors = recipient_predictors(frame, _Engine())

    assert predictors["household_gross_income"].tolist() == [25_000.0, 80_000.0]
    assert predictors["hbai_household_net_income"].tolist() == [20_000.0, 50_000.0]
    assert not set(UK_HBAI_GROSS_INCOME_DEDUCTIONS) & set(predictors.columns)


def test_recipient_predictors_read_the_vehicle_count_numerically() -> None:
    from types import SimpleNamespace

    from microcosm.build.uk_runtime.household_income import (
        UK_HBAI_GROSS_INCOME_DEDUCTIONS,
        UK_HBAI_NET_INCOME_PREDICTOR,
        UK_HBAI_NET_INCOME_VARIABLE,
    )
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_CONSUMPTION_ENGINE_PREDICTORS,
        recipient_predictors,
    )

    class _Engine:
        def materialize(self, frame, variables, period):
            n = len(frame.table("household"))
            return {name: np.full(n, 1.0) for name in variables}

        def variable_metadata(self, name):
            return SimpleNamespace(entity="household")

    frame = uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": [1, 2, 3],
                "person_benunit_id": [1, 2, 3],
                "person_household_id": [10, 20, 30],
                "age": [40.0, 35.0, 70.0],
            }
        ),
        benunit=pd.DataFrame({"benunit_id": [1, 2, 3]}),
        household=pd.DataFrame(
            {
                "household_id": [10, 20, 30],
                "household_weight": [1.0, 1.0, 1.0],
                "region": ["LONDON", "WALES", "SCOTLAND"],
                "tenure_type": ["OWNED_OUTRIGHT", "RENT_PRIVATELY", "OWNED_OUTRIGHT"],
                "accommodation_type": ["FLAT", "HOUSE_DETACHED", "FLAT"],
                "num_vehicles": [0, 2.6, 11],
            }
        ),
        time_period="2024",
    )

    predictors = recipient_predictors(frame, _Engine())

    assert predictors["num_vehicles"].tolist() == [0, 3, 5]
    assert predictors["num_vehicles"].dtype == np.int64
    # The HBAI deductions only build the NEED band's gross income, and the HBAI
    # net income, read before the reset to zero, keeps its predictor name.
    engine_columns = {
        UK_HBAI_NET_INCOME_PREDICTOR if name == UK_HBAI_NET_INCOME_VARIABLE else name
        for name in UK_LCFS_CONSUMPTION_ENGINE_PREDICTORS
        if name not in UK_HBAI_GROSS_INCOME_DEDUCTIONS
    }
    assert engine_columns | {"household_gross_income"} <= set(predictors.columns)
    assert UK_HBAI_NET_INCOME_VARIABLE not in predictors.columns
    without = uk_national_frame(
        person=frame.table("person"),
        benunit=frame.table("benunit"),
        household=frame.table("household").drop(columns=["num_vehicles"]),
        time_period="2024",
        household_weights=frame.weights_for("household").values,
    )
    with pytest.raises(KeyError, match="num_vehicles"):
        recipient_predictors(without, _Engine())


def test_fuel_flag_evidence_records_both_sides_at_design_weights() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import fuel_flag_evidence

    # Ten households or more in every group on both sides.
    donor = pd.DataFrame(
        {
            "household_weight": [1.0] * 20 + [2.0] * 20,
            "num_vehicles": [0] * 10 + [1] * 30,
            "petrol_spending": [0.0] * 20 + [10.0] * 20,
            "diesel_spending": [0.0] * 40,
        }
    )
    recipient = pd.DataFrame(
        {
            "num_vehicles": [0] * 10 + [1] * 20,
            "has_fuel_consumption": [False] * 10 + [True] * 10 + [False] * 10,
        }
    )
    evidence = fuel_flag_evidence(
        donor,
        recipient,
        recipient_weights=[1.0] * 20 + [2.0] * 10,
        ice_share_receipt={"rate": 0.9},
    )
    assert evidence["ice_share"] == {"rate": 0.9}
    assert evidence["donor"] == {
        "households": 40,
        "with_vehicles_share": pytest.approx(50 / 60),
        "positive_fuel_share": pytest.approx(40 / 60),
        "positive_fuel_share_among_vehicle_households": pytest.approx(40 / 50),
    }
    assert evidence["recipient"] == {
        "households": 30,
        "with_vehicles_share": pytest.approx(0.75),
        "flagged_share": pytest.approx(0.25),
        "flagged_share_among_vehicle_households": pytest.approx(1 / 3),
        "fuel_free_share_of_vehicles": pytest.approx(2 / 3),
    }


def test_fuel_flag_evidence_withholds_every_share_beside_a_thin_group() -> None:
    """The shares on one side difference into the households with and
    without a vehicle, crossed with fuel or none, so one group on one to
    nine sources withholds every share on that side (microcosm#1306 review)."""

    from microcosm.build.uk_runtime.lcfs_consumption import fuel_flag_evidence

    donor = pd.DataFrame(
        {
            "household_weight": [1.0, 1.0, 2.0],
            "num_vehicles": [0, 1, 2],
            "petrol_spending": [0.0, 0.0, 10.0],
            "diesel_spending": [0.0, 0.0, 0.0],
        }
    )
    # Twenty buyers and ten households without a vehicle, but two
    # fuel-free vehicle households.
    recipient = pd.DataFrame(
        {
            "num_vehicles": [0] * 10 + [1] * 22,
            "has_fuel_consumption": [False] * 10 + [True] * 20 + [False] * 2,
        }
    )
    evidence = fuel_flag_evidence(
        donor,
        recipient,
        recipient_weights=np.ones(32),
        ice_share_receipt={"rate": 0.9},
    )
    # Three donors read "3-9", the band from the floor of three; each of their
    # groups rests on one, so every share beside them is withheld.
    assert evidence["donor"] == {
        "households": "3-9",
        "with_vehicles_share": "<3",
        "positive_fuel_share": "<3",
        "positive_fuel_share_among_vehicle_households": "<3",
    }
    assert evidence["recipient"] == {
        "households": 32,
        "with_vehicles_share": "<3",
        "flagged_share": "<3",
        "flagged_share_among_vehicle_households": "<3",
        "fuel_free_share_of_vehicles": "<3",
    }


def test_fuel_flag_evidence_counts_the_cars_in_fuel_free_households() -> None:
    """The flag is per household, so a household with a petrol car beside a
    zero-emission one buys fuel: the receipt sets the fuel-free share of
    vehicles beside the per-car share (microcosm#1306 review)."""

    from microcosm.build.uk_runtime.lcfs_consumption import fuel_flag_evidence

    donor = pd.DataFrame(
        {
            "household_weight": [1.0],
            "num_vehicles": [1],
            "petrol_spending": [10.0],
            "diesel_spending": [0.0],
        }
    )
    recipient = pd.DataFrame(
        {
            "num_vehicles": [1] * 12 + [2] * 10 + [1] * 10 + [0] * 12,
            "has_fuel_consumption": [True] * 22 + [False] * 22,
        }
    )
    evidence = fuel_flag_evidence(
        donor,
        recipient,
        recipient_weights=np.ones(44),
        ice_share_receipt={"rate": 0.96},
    )["recipient"]
    assert evidence["flagged_share_among_vehicle_households"] == pytest.approx(22 / 32)
    # Forty-two vehicles, ten of them in the ten fuel-free households.
    assert evidence["fuel_free_share_of_vehicles"] == pytest.approx(10 / 42)
    # Copies of one source household count once: the ten fuel-free rows are
    # copies of two sources, so every share is withheld.
    sources = list(range(22)) + [100, 100, 100, 100, 100, 101, 101, 101, 101, 101]
    sources += list(range(200, 212))
    withheld = fuel_flag_evidence(
        donor,
        recipient,
        recipient_weights=np.ones(44),
        ice_share_receipt={"rate": 0.96},
        sources=sources,
    )["recipient"]
    assert withheld["fuel_free_share_of_vehicles"] == "<3"
    assert withheld["flagged_share"] == "<3"


def test_post_imputation_rake_fits_all_four_need_margins_in_kwh() -> None:
    # Regression for the licensed-build finding: the manifest declares a
    # four-margin post-imputation rake (income -> tenure -> accommodation ->
    # region); the incumbent hits the tenure/accommodation cells to ~1 %.
    # Since microcosm#890 the margins are the vendored NEED mean kWh (the
    # shape), the rake runs in kWh at the FY2024-25 QEP average prices paid,
    # geography by geography, the gas connection is imposed at the published
    # meter share and one factor per fuel levels the frame to the DESNZ total.
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.energy_pricing import (
        ELECTRICITY_KWH,
        ENGLAND_AND_WALES_GEOGRAPHY_ID,
        GAS_KWH,
        SCOTLAND_GEOGRAPHY_ID,
        kwh_to_spend,
        rake_energy_kwh,
        spend_to_kwh,
    )
    from microcosm.build.uk_runtime.lcfs_consumption import (
        GasPayerDraws,
        energy_spend_to_kwh,
        lcfs_energy_pricing,
        rake_recipient_energy,
    )

    stage = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    energy = lcfs_energy_pricing(stage)
    assert energy is not None
    assert energy.gas_connected == "published_meter_share"
    assert energy.disconnect_rule == "identity_uniform_order"
    assert energy.disconnect_seed == 0
    rng = np.random.default_rng(3)
    n = 2400
    household = pd.DataFrame(
        {
            "electricity_consumption": rng.uniform(400.0, 2000.0, n),
            "gas_consumption": np.where(
                rng.random(n) < 0.05, 0.0, rng.uniform(300.0, 1500.0, n)
            ),
        }
    )
    income = rng.uniform(5e3, 2e5, n)
    tenure = rng.choice(["OWNED_OUTRIGHT", "RENT_PRIVATELY", "RENT_FROM_COUNCIL"], n)
    accommodation = rng.choice(["HOUSE_DETACHED", "FLAT", "OTHER"], n)
    region = rng.choice(["LONDON", "WALES", "SCOTLAND", "NORTHERN_IRELAND"], n)
    # Weights summing to the UK's households, so the DESNZ level gives each
    # household a plausible kWh and the domestic ceilings bind only on outliers.
    weights = rng.uniform(0.5, 2.0, n)
    weights *= UK_HOUSEHOLDS / weights.sum()

    raked, receipt = rake_recipient_energy(
        household,
        energy=energy,
        region=region,
        income=income,
        tenure=tenure,
        accommodation=accommodation,
        weights=weights,
        iterations=50,
        identity=np.arange(1, n + 1),
        gas_payers=GasPayerDraws(
            probability=np.full(n, 0.5),
            positive_spend=np.full(n, 600.0),
            receipt={"rule": "gas_payer_probability_order"},
            fit_weight_records=(),
        ),
    )
    assert receipt["gas_connection"]["disconnect_rule"] == "identity_uniform_order"
    assert receipt["gas_connection"]["seed"] == 0
    assert receipt["gas_connection"]["connect_rule"] == "gas_payer_probability_order"
    elec = raked["electricity_consumption"].to_numpy(dtype=float)
    gas = raked["gas_consumption"].to_numpy(dtype=float)
    factor = receipt["level_factor"]
    margins = energy.margins.targets

    def wmean_kwh(spend, fuel, mask):
        # NEED gas means are per gas-metered household: average gas over the
        # connected (positive) rows of the cell only, electricity over all.
        if fuel == "gas":
            mask = mask & (spend > 0)
        kwh = spend_to_kwh(
            spend[mask],
            frs_region=region[mask],
            fuel=fuel,
            prices=energy.prices,
            connected=None if fuel == "electricity" else spend[mask] > 0,
        )
        return float((kwh * weights[mask]).sum() / weights[mask].sum())

    # Region is the last margin swept, so it fits the levelled target exactly.
    london = region == "LONDON"
    target = (
        margins["region"][(ENGLAND_AND_WALES_GEOGRAPHY_ID, "london")][ELECTRICITY_KWH]
        * factor[ELECTRICITY_KWH]
    )
    assert abs(wmean_kwh(elec, "electricity", london) - target) / target < 1e-6
    scotland = region == "SCOTLAND"
    target = (
        margins["region"][(SCOTLAND_GEOGRAPHY_ID, "all_dwellings")][GAS_KWH]
        * factor[GAS_KWH]
    )
    assert abs(wmean_kwh(gas, "gas", scotland) - target) / target < 1e-6
    assert receipt["fit"]["region"]["max_abs_relative_deviation"][GAS_KWH] < 1e-9
    # Earlier margins settle within a band over 50 iterations (the synthetic
    # categories are mutually inconsistent, so the sweep compromises), per
    # geography: E&W owner-occupiers against the E&W row, not Scotland's.
    ew_owner = np.isin(region, ["LONDON", "WALES"]) & (tenure == "OWNED_OUTRIGHT")
    target = (
        margins["tenure"][(ENGLAND_AND_WALES_GEOGRAPHY_ID, "owner_occupied")][GAS_KWH]
        * factor[GAS_KWH]
    )
    assert abs(wmean_kwh(gas, "gas", ew_owner) - target) / target < 0.15
    # The level: the design-weighted kWh totals are the published DESNZ totals.
    for fuel, spend in ((ELECTRICITY_KWH, elec), (GAS_KWH, gas)):
        kwh = spend_to_kwh(
            spend,
            frs_region=region,
            fuel=fuel.split("_")[0],
            prices=energy.prices,
            connected=None if fuel == ELECTRICITY_KWH else spend > 0,
        )
        assert float(np.dot(kwh, weights)) == pytest.approx(
            energy.level[fuel], rel=1e-6
        )
        assert receipt["level"][fuel]["frame_kwh_after"] == pytest.approx(
            energy.level[fuel], rel=1e-9
        )
    # The gas connection: each GB region sits at its published meter share
    # (the synthetic draw starts at 95 % connected, above every share), and
    # Northern Ireland keeps the positive-gas rule.
    shares = energy.connection_shares
    assert shares is not None
    for name in ("LONDON", "WALES", "SCOTLAND"):
        mask = region == name
        achieved = float(weights[mask & (gas > 0)].sum() / weights[mask].sum())
        assert abs(achieved - shares[name]) < 0.01, name
        entry = receipt["gas_connection"]["by_region"][name]
        assert entry["rows_disconnected"] > 0 and entry["shortfall"] == 0.0
    ni = region == "NORTHERN_IRELAND"
    assert receipt["gas_connection"]["by_region"]["NORTHERN_IRELAND"]["rule"] == (
        "positive_gas_spend"
    )
    zero_gas = household["gas_consumption"].to_numpy() == 0.0
    assert (gas[ni & ~zero_gas] > 0.0).all()
    # With tenure as the last margin swept it fits to the sweep's own tolerance.
    in_kwh = energy_spend_to_kwh(household, energy=energy, region=region)
    two_margin, _ = rake_energy_kwh(
        in_kwh,
        margins=energy.margins,
        frs_region=region,
        income=income,
        weights=weights,
        iterations=50,
        tenure=tenure,
        gas_connected=in_kwh[GAS_KWH].to_numpy(dtype=float) > 0,
    )
    gas_two = two_margin[GAS_KWH].to_numpy(dtype=float)
    connected_owner = ew_owner & (gas_two > 0)
    fitted = float(
        (gas_two[connected_owner] * weights[connected_owner]).sum()
        / weights[connected_owner].sum()
    )
    shape = margins["tenure"][(ENGLAND_AND_WALES_GEOGRAPHY_ID, "owner_occupied")][
        GAS_KWH
    ]
    assert abs(fitted - shape) / shape < 1e-6
    # Northern Ireland has no NEED table: untouched by every margin, so its
    # electricity moves by the level factor alone through the NI pricing.
    before_kwh = spend_to_kwh(
        household["electricity_consumption"].to_numpy()[ni],
        frs_region=region[ni],
        fuel="electricity",
        prices=energy.prices,
    )
    np.testing.assert_allclose(
        elec[ni],
        kwh_to_spend(
            before_kwh * factor[ELECTRICITY_KWH],
            frs_region=region[ni],
            fuel="electricity",
            prices=energy.prices,
        ),
    )
    # Disconnected and never-connected households carry no gas fixed cost.
    assert (gas[zero_gas] == 0.0).all()
    assert receipt["unit"] == "kwh"
    assert receipt["margins"] == ["income", "tenure", "accommodation", "region"]
    assert receipt["margins_period_value"] == 2024
    assert 0.7 < receipt["gas_connected_share"] < 0.9
    assert receipt["gas_rake_population"] == "gas_connected_rows"
    assert receipt["gas_connected_rows"] == int((gas > 0).sum())


def _excise_lines(
    rows: np.ndarray, p602: np.ndarray, p611: np.ndarray, p609: np.ndarray
) -> dict[str, np.ndarray]:
    """The excise diary lines inside P602, P611 and P609 (microcosm#1359).

    Deterministic, so a donor's random draws keep their stream: tobacco on one
    donor in four, all of P602 on one in twelve, the rest alcohol brought
    home; drinks away from home on one donor in three, a few pennies past
    P611 on one in thirty-seven, as the tab's rounding of P611 allows; and
    gambling stakes, a twentieth of P609, on one donor in five.
    """

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_GAMBLING_STAKE_CODES,
        UK_LCFS_OFF_TRADE_ALCOHOL_CODES,
        UK_LCFS_ON_TRADE_ALCOHOL_CODES,
    )

    p602 = np.asarray(p602, dtype=float)
    p611 = np.asarray(p611, dtype=float)
    tobacco = np.where(rows % 12 == 0, p602, np.where(rows % 4 == 0, 0.3 * p602, 0.0))
    lines = {
        "c22111": 0.7 * tobacco,
        "c22121": np.zeros(len(rows)),
        "c22131": 0.3 * tobacco,
    }
    mix = (0.2, 0.3, 0.05, 0.1, 0.05, 0.1, 0.2)
    lines.update(
        {
            code: share * (p602 - tobacco)
            for code, share in zip(UK_LCFS_OFF_TRADE_ALCOHOL_CODES, mix, strict=True)
        }
    )
    on_trade = np.where(
        rows % 37 == 5, p611 + 0.03, np.where(rows % 3 == 0, 0.25 * p611, 0.0)
    )
    lines.update(
        {
            code: on_trade / len(UK_LCFS_ON_TRADE_ALCOHOL_CODES)
            for code in UK_LCFS_ON_TRADE_ALCOHOL_CODES
        }
    )
    stakes = np.where(rows % 5 == 0, 0.05 * np.asarray(p609, dtype=float), 0.0)
    lines.update(
        {
            code: stakes / len(UK_LCFS_GAMBLING_STAKE_CODES)
            for code in UK_LCFS_GAMBLING_STAKE_CODES
        }
    )
    return lines


def _synthetic_lcfs_donor(
    n: int = 240, seed: int = 4
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows = np.arange(n)
    household = {
        "case": rows + 1,
        "g018": 1 + rows % 3,
        "g019": rows % 3,
        "gorx": 1 + rows % 12,
        "a124": rows % 4,
        "p389p": rng.uniform(100.0, 1500.0, n),
        "p344p": rng.uniform(150.0, 2000.0, n),
        "cal_weight_annual": rng.uniform(0.5, 2.0, n),
        "a122": 1 + rows % 8,
        "a121": 1 + rows % 8,
        "b226": rng.uniform(0.0, 30.0, n),
        "b489": rng.uniform(0.0, 30.0, n),
        "b490": rng.uniform(0.0, 20.0, n),
        "p537": rng.uniform(10.0, 60.0, n),
    }
    for code in (
        "p601",
        "p602",
        "p603",
        "p604",
        "p605",
        "p606",
        "p607",
        "p608",
        "p609",
        "p610",
        "p611",
        "p612",
    ):
        household[code] = rng.uniform(1.0, 200.0, n)
    # No fuel without a car, and half the one-car diaries record no purchase
    # either (the two-week diary's zeros the road-fuel redraw corrects).
    no_fuel = (rows % 4 == 0) | (rows % 8 == 1)
    household["c72211"] = np.where(no_fuel, 0.0, rng.uniform(5.0, 80.0, n))
    household["c72212"] = np.where(no_fuel, 0.0, rng.uniform(0.0, 40.0, n))
    # Other motor fuels inside 07.2.2, deterministic so the draws below keep
    # their stream.
    household["c72213"] = np.where(rows % 10 == 1, 0.5, 0.0)
    for code in BUS_FARE_LCFS_CODES:
        household[code] = np.where(rng.random(n) < 0.55, 0.0, rng.uniform(1.0, 30.0, n))
    # The labelled energy parts (microcosm#1164), deterministic so the draws
    # below keep their stream: an electricity account everywhere, a gas account
    # on five households in six, oil on a few.
    household.update(
        _energy_codes(
            n,
            b175=20.0 + rows % 15,
            b489=20.0 + rows % 15,
            b170=np.where(rows % 6 == 0, 0.0, 10.0 + rows % 9),
            b490=np.where(rows % 6 == 0, 0.0, 10.0 + rows % 9),
            b226=household["b226"],
            b017=np.where(rows % 20 == 3, 5.0, 0.0),
        )
    )
    household.update(
        _excise_lines(rows, household["p602"], household["p611"], household["p609"])
    )
    # The licence fee paid (b181) on four diaries in five, deterministic so the
    # draws keep their stream (microcosm#2040).
    household["b181"] = np.where(rows % 5 == 3, 0.0, 3.26)
    person = pd.DataFrame(
        {
            "case": rows + 1,
            "p008p": rng.uniform(0.0, 900.0, n),
            "p047p": rng.uniform(0.0, 100.0, n),
            "p037p": np.where(rows % 7 == 0, 15.0, 0.0),
            "p049p": rng.uniform(0.0, 200.0, n),
            # Each diary household's one member's age, for the licence's
            # oldest-member age band (microcosm#2040).
            "a005p": 20 + (rows * 7) % 70,
            # Pension Credit (p038) on one member in three, deterministic so
            # the draws keep their stream: the licence fit leaves out the
            # households aged 75 or over among them (microcosm#2040).
            "p038": np.where(rows % 3 == 1, 40.0, 0.0),
        }
    )
    return person, pd.DataFrame(household)


def _synthetic_lcfs_stage(household_columns=None, *, excise=True, gambling=True):
    """The committed lcfs_consumption stage on synthetic inputs, minus the engine.

    The aging step needs the installed engine and is dropped; the QRF and
    the gambling top-up's stake forest are shrunk to four trees.
    ``household_columns(n)`` adds frame columns; with ``excise=False`` the
    excise step is dropped, and with it the top-up that re-keys it; with
    ``gambling=False`` the top-up alone. The fuel flag's income gradient reads
    synthetic NTS cars (microcosm#1095 B3, J2); the road-fuel level keeps one
    factor, since K's household mix reads the dropped aging's litre-proxy
    rows (its own tests cover it).
    """

    import dataclasses
    from types import SimpleNamespace

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.source_manifest import SourceOperationSpec

    committed = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    operations = []
    for operation in committed.operations:
        if operation.kind == "age_donor_columns":
            continue
        if not excise and operation.kind == "level_excise_quantities":
            continue
        if operation.kind == "top_up_gambling_participation":
            if not (excise and gambling):
                continue
            operation = SourceOperationSpec(
                kind=operation.kind,
                parameters={**operation.parameters, "n_estimators": 4},
            )
        if operation.kind == "draw_budget_and_mix":
            operation = SourceOperationSpec(
                kind=operation.kind,
                parameters={**operation.parameters, "n_estimators": 4},
            )
        if operation.kind == "level_road_fuel":
            operation = SourceOperationSpec(
                kind=operation.kind,
                parameters={
                    key: value
                    for key, value in operation.parameters.items()
                    if key not in ("mix_rule", "nts_cars")
                },
            )
        operations.append(operation)
    stage = dataclasses.replace(committed, operations=tuple(operations))

    rng = np.random.default_rng(21)
    n = 360
    regions = np.array(
        ["LONDON", "SOUTH_EAST", "NORTH_WEST", "SCOTLAND", "WALES", "NORTHERN_IRELAND"]
    )[np.arange(n) % 6]
    household = pd.DataFrame(
        {
            "household_id": np.arange(1, n + 1),
            # Summing to about the UK's households, so the DESNZ energy level
            # gives each household a plausible kWh under the domestic ceilings.
            "household_weight": rng.uniform(0.5, 3.0, n) * (UK_HOUSEHOLDS / (1.75 * n)),
            "region": regions,
            "tenure_type": np.array(
                ["OWNED_OUTRIGHT", "RENT_PRIVATELY", "RENT_FROM_COUNCIL"]
            )[np.arange(n) % 3],
            "accommodation_type": np.array(
                ["HOUSE_DETACHED", "FLAT", "HOUSE_TERRACED"]
            )[np.arange(n) % 3],
            "num_vehicles": np.arange(n) % 3,
            "household_gross_income": rng.uniform(5e3, 9e4, n),
            **(household_columns(n) if household_columns else {}),
        }
    )
    ages = rng.integers(1, 90, 2 * n).astype(float)
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, 2 * n + 1),
            "person_benunit_id": np.repeat(np.arange(1, n + 1), 2),
            "person_household_id": np.repeat(np.arange(1, n + 1), 2),
            "age": ages,
            # As the spine spells it; the gambling top-up reads it.
            "gender": np.where(np.arange(2 * n) % 2 == 0, "MALE", "FEMALE"),
            # The nts_bus_travel stage's cells: journeys per series and the
            # statutory concessionary eligibility (here, 66 and over).
            "bus_in_london_trips": np.where(
                np.repeat(regions, 2) == "LONDON", rng.uniform(0, 200, 2 * n), 0.0
            ),
            "other_local_bus_trips": np.where(
                np.repeat(regions, 2) == "LONDON", 0.0, rng.uniform(0, 120, 2 * n)
            ),
            "bus_pass_eligible": ages >= 66,
        }
    )
    frame = uk_national_frame(
        person=person,
        benunit=pd.DataFrame({"benunit_id": np.arange(1, n + 1)}),
        household=household,
        time_period="2024",
    )

    class _Engine:
        country = "uk"

        def variable_metadata(self, name):
            return SimpleNamespace(entity="household")

        def materialize(self, frame, variables, period):
            rows = len(frame.table("household"))
            values = {
                "employment_income": rng.uniform(0.0, 5e4, rows),
                "self_employment_income": rng.uniform(0.0, 5e3, rows),
                "private_pension_income": rng.uniform(0.0, 1e4, rows),
                "hbai_household_net_income_before_reset_to_zero": frame.table(
                    "household"
                )["household_gross_income"].to_numpy()
                * 0.8,
                # The NEED band adds the HBAI deductions back (microcosm#1164).
                "income_tax": frame.table("household")[
                    "household_gross_income"
                ].to_numpy()
                * 0.2,
                # The fuel flag's income fifths divide by the equivalence scale.
                "household_equivalisation_bhc": np.full(rows, 1.5),
            }
            return {name: values.get(name, np.zeros(rows)) for name in variables}

    # Thirty kept cars an income fifth, 10 + 2q of them zero-emission.
    fifth = np.repeat(np.arange(1, 6), 30)
    position = np.tile(np.arange(30), 5)
    nts_household = pd.DataFrame(
        {"HouseholdID": np.arange(1, 151), "W3": 1.0, "HHIncQISEngTS_B01ID": fifth}
    )
    nts_vehicle = pd.DataFrame(
        {
            "HouseholdID": np.arange(1, 151),
            "SurveyYear": 2024,
            "VehType_B03ID": 1,
            "CarOwn_B01ID": 1,
            "VehPropTypeTS_B01ID": np.where(position % 2 == 0, 1, 2),
            "VehCO2Bands_B01ID": np.where(position < 10 + 2 * fifth, 1, 7),
            "VehAnMileage": 6000.0,
            "VehComMile": 1000.0,
            "VehPriMile": 4000.0,
            # The vehicle excise duty inputs' Table A-M band, engine size and age.
            "VehCO2Tax2008_B01ID": np.where(position < 10 + 2 * fifth, 1, 4),
            "EngineCap": 1400.0,
            "VehAge_B01ID": 1 + position % 14,
        }
    )
    donor_person, donor_household = _synthetic_lcfs_donor()
    transform = UKLCFSConsumptionStageTransform(
        stage=stage,
        engine=_Engine(),
        lcfs_household=donor_household,
        lcfs_person=donor_person,
        nts_household=nts_household,
        nts_vehicle=nts_vehicle,
    )
    return SimpleNamespace(
        transform=transform,
        frame=frame,
        household=household,
        person=person,
        regions=regions,
        n=n,
        donor_household=donor_household,
    )


def test_the_support_clip_receipt_gives_the_frames_clone_count() -> None:
    """Every geographic clone's draws are clipped, so the clip receipt gives
    the frame's clone count from two clones up, for the support-clip check to
    multiply its row allowances by; a one-clone receipt keeps its form
    (microcosm#931)."""

    from test_support.microcosm_build.uk_clone_first_frames import clone_first_frame

    def clip(clones: int) -> dict:
        synthetic = _synthetic_lcfs_stage()
        frame = synthetic.frame
        synthetic.transform(frame if clones == 1 else clone_first_frame(frame, clones))
        return synthetic.transform.checkpoint_metadata()["evidence"]["support_clip"]

    one = clip(1)
    assert set(one) == {"columns"}
    cloned = clip(3)
    assert cloned["clone_count"] == 3
    assert set(cloned) == {"columns", "clone_count"}
    assert all(
        receipt["rows_considered"] == 3 * one["columns"][column]["rows_considered"]
        for column, receipt in cloned["columns"].items()
    )


def test_stage_transform_prices_bus_fares_from_journeys() -> None:
    """End to end on synthetic inputs: the committed declaration minus the engine.

    The aging step needs the installed engine and is dropped; the QRF is
    shrunk to four trees. Everything else is the committed lcfs_consumption
    stage (#890 A, E2; #930 pricing).
    """

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_CONSUMPTION_ENGINE_PREDICTORS,
        UK_LCFS_CONSUMPTION_OUTPUT_COLUMNS,
        UK_LCFS_CONSUMPTION_PERSON_OUTPUT_COLUMNS,
    )

    synthetic = _synthetic_lcfs_stage()
    transform, frame, household = (
        synthetic.transform,
        synthetic.frame,
        synthetic.household,
    )
    person, regions, n = synthetic.person, synthetic.regions, synthetic.n
    donor_household = synthetic.donor_household
    result = transform(frame)

    out = result.table("household")
    assert set(UK_LCFS_CONSUMPTION_OUTPUT_COLUMNS) <= set(out.columns)
    # The vehicle excise duty inputs are the person's (microcosm#1095 B3).
    assert set(UK_LCFS_CONSUMPTION_PERSON_OUTPUT_COLUMNS) <= set(
        result.table("person").columns
    )
    # The draw's budget and mix forests, which give every spend target and
    # excise share (microcosm#1717), the road-fuel redraw's total and petrol
    # share, the prepayment-meter and TV licence flags (microcosm#1110,
    # microcosm#2040), the gas-payer classifier and amount model the connection
    # walk reads (microcosm#1164), then each gambling key's propensity and
    # stake model the participation walk reads (microcosm#1359).
    assert len(transform.fit_weight_records) == 12
    assert [
        record.fit_name.rsplit(":", 1)[1] for record in transform.fit_weight_records[:2]
    ] == ["budget", "mix"]
    assert [
        record.fit_name.rsplit(":", 1)[1]
        for record in transform.fit_weight_records[-9:]
    ] == [
        "petrol_share_of_road_fuel",
        "uses_energy_prepayment_meter",
        "pays_tv_licence_fee",
        "gas_payer",
        "gas_payer_amount",
        "national_lottery_participation",
        "national_lottery_participation_stake",
        "betting_and_gaming_participation",
        "betting_and_gaming_participation_stake",
    ]
    assert out["uses_energy_prepayment_meter"].dtype == bool
    # The licence gate's probability, which tv_licence_holding draws the TV
    # licence inputs from after Pension Credit take-up; the stage writes no
    # input itself (microcosm#2040).
    probability = out["tv_licence_holding_probability"].to_numpy(dtype=float)
    assert ((probability >= 0.0) & (probability <= 1.0)).all()
    assert not {"household_owns_tv", "would_evade_tv_licence_fee"} & set(out.columns)
    licence = transform.checkpoint_metadata()["evidence"]["pays_tv_licence_fee"]
    assert licence["probability_output"] == "tv_licence_holding_probability"
    assert licence["recipient_probability_share"] == pytest.approx(
        np.average(probability, weights=household["household_weight"])
    )
    assert licence["excluded_donors"]["person_codes"] == ["p038"]
    assert "uses_energy_prepayment_meter" in transform.checkpoint_metadata()["evidence"]
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_CONSUMPTION_MASS_CONSERVATION_REASON,
    )

    receipt = result.mass_log[-1]
    assert receipt.reason == UK_LCFS_CONSUMPTION_MASS_CONSERVATION_REASON
    assert receipt.old_total == receipt.new_total > 0
    assert receipt.declared_factor == 1.0
    materialize = next(
        operation
        for operation in transform.stage.operations
        if operation.kind == "materialize_rules_engine_predictors"
    )
    assert (
        tuple(materialize.parameters["predictors"])
        == UK_LCFS_CONSUMPTION_ENGINE_PREDICTORS
    )
    evidence = transform.checkpoint_metadata()["evidence"]
    assert {
        "support_clip",
        "has_fuel_consumption",
        "bus_pricing",
        "energy_pricing",
        "energy_rake",
        "budget_and_mix",
        "decile_fit",
    } <= set(evidence)
    # The draw's range step and the mixes behind each decile are on record
    # (microcosm#1717).
    assert set(evidence["budget_and_mix"]["range_step"]) == {"redrawn", "moved_budget"}
    assert "effective_mix_donors_by_region" in evidence["decile_fit"]
    # The excise shares are scratch: neither they nor the spending they give
    # reach the frame (microcosm#1359), and the receipt sets the frame's part
    # of each total beside the donor's.
    from microcosm.build.uk_runtime.lcfs_consumption import UK_LCFS_EXCISE_SHARES

    scratch = {
        *UK_LCFS_EXCISE_SHARES,
        "tobacco_spending",
        "off_trade_alcohol_spending",
        "on_trade_alcohol_spending",
        "gambling_stakes",
    }
    assert not scratch & set(out.columns)
    assert not scratch & set(evidence["support_clip"]["columns"])
    shares = evidence["excise_shares"]
    assert set(shares) == set(UK_LCFS_EXCISE_SHARES)
    tobacco = shares["tobacco_share_of_alcohol_and_tobacco"]
    assert tobacco["total"] == "alcohol_and_tobacco_consumption"
    assert tobacco["frame"]["draws_outside_unit_interval"] == 0
    assert 0.0 < tobacco["frame"]["share_of_total"] < 1.0
    assert 0.0 < tobacco["frame"]["positive_share"] < 1.0
    assert tobacco["donor"]["positive_support"] == "30+"
    assert tobacco["donor"]["clipped_at_one"] == 0
    # The synthetic P602 is its ten lines, so no donor's total sits beside them.
    assert tobacco["donor"]["total_beside_lines"] == 0.0
    on_trade = shares["on_trade_alcohol_share_of_restaurants_and_hotels"]
    assert on_trade["total"] == "restaurants_and_hotels_consumption"
    assert on_trade["frame"]["draws_outside_unit_interval"] == 0
    # Seven donors' drinks pass P611 by pennies and are held at one.
    assert on_trade["donor"]["clipped_at_one"] == "3-9"
    assert "total_beside_lines" not in on_trade["donor"]
    gambling = shares["gambling_stakes_share_of_recreation"]
    assert gambling["total"] == "recreation_consumption"
    assert gambling["frame"]["draws_outside_unit_interval"] == 0
    assert gambling["donor"]["positive_support"] == "30+"
    assert evidence["energy_pricing"]["payment_method"] == "all"
    assert evidence["energy_pricing"]["vat_treatment"] == "including_vat"
    assert evidence["energy_pricing"]["gas_connection"]["rule"] == (
        "published_meter_share"
    )
    assert evidence["energy_rake"]["unit"] == "kwh"
    assert evidence["energy_rake"]["margins_period_value"] == 2024
    assert evidence["energy_rake"]["level"]["gas_kwh"]["factor"] > 0
    assert evidence["energy_rake"]["gas_connection"]["rule"] == "published_meter_share"
    # The aging step is dropped in this engine-free run, so no litres audit
    # and no division capture (both read the aging's target year).
    assert "fuel_litres_audit" not in evidence
    assert "division_capture" not in evidence
    assert "donor_aging" not in evidence
    # Fuel: no vehicles means no fuel; the fuel-buyer share came from VEH1103.
    no_vehicle = household["num_vehicles"].to_numpy() == 0
    assert (out.loc[no_vehicle, "petrol_spending"] == 0.0).all()
    assert 0.95 < evidence["has_fuel_consumption"]["ice_share"]["rate"] < 0.97
    # Road fuel: petrol plus diesel at prior weights is ONS 07.2.2 for 2024
    # less the donor's own other-fuels share (#1113).
    level = evidence["road_fuel_level"]
    assert level["coicop"] == "07.2.2" and level["period_value"] == 2024
    weight = donor_household["cal_weight_annual"].to_numpy()
    fuels = donor_household[["c72211", "c72212", "c72213"]].to_numpy()
    assert level["other_fuels_share"] == pytest.approx(
        weight @ fuels[:, 2] / (weight @ fuels.sum(axis=1))
    )
    assert level["level"] == pytest.approx(
        level["published"] * (1.0 - level["other_fuels_share"])
    )
    road_fuel = out[["petrol_spending", "diesel_spending"]].to_numpy().sum(axis=1)
    assert result.weights_for("household").values @ road_fuel == pytest.approx(
        level["level"]
    )
    assert level["frame_after"] == pytest.approx(level["level"])
    assert (out.loc[no_vehicle, "diesel_spending"] == 0.0).all()
    # Incidence: every flagged fuel-car household carries road fuel (#1113).
    flagged = out["has_fuel_consumption"].to_numpy(dtype=bool)
    assert (road_fuel[flagged] > 0).all() and (road_fuel[~flagged] == 0).all()
    incidence = evidence["road_fuel_incidence"]
    assert incidence["flagged_zero_before"] > 0
    assert incidence["flagged_zero_after"] == 0
    assert incidence["regimes"]["road_fuel_total"] == "positive_only"
    assert level["frame_before"] == pytest.approx(incidence["weighted_total_after"])
    # The receipts the stage writes are the ones its gates read.
    from microcosm.build.uk_runtime.stage_health import uk_stage_health_gate

    # Totals contain their levelled components (#1113).
    energy = out[["electricity_consumption", "gas_consumption"]].sum(axis=1)
    assert (out["housing_water_and_electricity_consumption"] >= energy).all()
    # Transport holds the levelled road fuel and the priced bus fares together.
    bus = out["bus_fare_spending"].to_numpy(dtype=float)
    assert (out["transport_consumption"] >= road_fuel + bus - 1e-9).all()
    recomposed = evidence["recomposed_totals"]["parents"]
    household_weights = result.weights_for("household").values
    assert recomposed["transport_consumption"]["weighted_components"] == (
        pytest.approx(level["level"] + household_weights @ bus)
    )
    assert recomposed["housing_water_and_electricity_consumption"][
        "weighted_total"
    ] == pytest.approx(
        result.weights_for("household").values
        @ out["housing_water_and_electricity_consumption"].to_numpy()
    )
    gates = [
        gate
        for gate in load_country_spec("uk").gates.gates
        if gate.id
        in {
            "uk_stage_lcfs_consumption_road_fuel_incidence",
            "uk_stage_lcfs_consumption_road_fuel_level",
            "uk_stage_lcfs_consumption_recomposed_totals",
        }
    ]
    assert len(gates) == 3
    # Every spend level is on calendar 2024; this run drops the aging step,
    # so the basis gate fails on exactly that receipt.
    basis = uk_stage_health_gate(
        evidence=evidence,
        stage="lcfs_consumption",
        check="consumption_basis",
        parameters={
            "stage": "lcfs_consumption",
            "check": "consumption_basis",
            "period_type": "calendar_year",
            "period_value": 2024,
        },
    )
    assert not basis.passed
    assert list(basis.failures) == [
        "lcfs_consumption: the stage recorded no donor_aging receipt."
    ], basis.failures
    assert evidence["energy_pricing"]["level"]["period_type"] == "calendar_year"
    assert evidence["bus_pricing"]["price_year"] == 2024
    for gate in gates:
        # Each entry's check name is ``uk_stage_<check>``.
        assert gate.gate.startswith("uk_stage_"), gate.gate
        check = gate.gate.removeprefix("uk_stage_")
        if check == "road_fuel_level":
            # The committed level declares K's household mix (microcosm#1095
            # B3), which reads the dropped aging's litre-proxy rows: this
            # run levels by one factor, so the gate refuses on exactly that.
            with pytest.raises(ValueError, match="road_fuel_level.mix must be"):
                uk_stage_health_gate(
                    evidence=evidence,
                    stage="lcfs_consumption",
                    check=check,
                    parameters=gate.parameters,
                )
            continue
        checked = uk_stage_health_gate(
            evidence=evidence,
            stage="lcfs_consumption",
            check=check,
            parameters=gate.parameters,
        )
        assert checked.passed, checked.failures
    # Bus: fares are journeys times the published yield in every priced region;
    # Wales keeps the chain's raw draw, clipped to donor support.
    pricing = evidence["bus_pricing"]
    assert pricing["chain_conditioned_on"] == "raw_draw"
    assert pricing["unpriced_regions"] == ["WALES"]
    wales = regions == "WALES"
    assert pricing["households_priced"] == int((~wales).sum())
    assert set(pricing["by_area"]) == {
        "london_series",
        "england_outside_london",
        "scotland",
        "northern_ireland",
    }
    fares = out["bus_fare_spending"].to_numpy()
    prices = pricing["prices"]
    fare_per_trip = {
        "LONDON": prices["england_outside_london"]["fare_per_trip"],
        "SOUTH_EAST": prices["england_outside_london"]["fare_per_trip"],
        "NORTH_WEST": prices["england_outside_london"]["fare_per_trip"],
        "SCOTLAND": prices["scotland"]["fare_per_trip"],
        "NORTHERN_IRELAND": prices["northern_ireland"]["fare_per_trip"],
    }
    london_fare = prices["london_series"]["fare_per_trip"]
    expected = np.zeros(n)
    for row in person.itertuples(index=False):
        h = int(row.person_household_id) - 1
        region = regions[h]
        if region == "WALES" or row.bus_pass_eligible:
            continue
        expected[h] += row.bus_in_london_trips * london_fare
        expected[h] += row.other_local_bus_trips * fare_per_trip[region]
    assert np.allclose(fares[~wales], expected[~wales])
    donor_max = donor_household[list(BUS_FARE_LCFS_CODES)].sum(axis=1).max() * (
        365.25 / 7
    )
    assert fares[wales].max() <= donor_max + 1e-6
    # Every published factor is on the receipt beside its source records.
    london = prices["london_series"]
    assert london["yield_per_fare_paying_boarding"] == pytest.approx(
        london["receipts"]["value"]
        / (london["boardings"]["value"] - london["concessionary"]["value"])
    )
    assert london["boardings_per_trip"] == pytest.approx(
        london["boardings"]["value"]
        / (london["trips_per_person"]["value"] * london["population"]["value"])
    )
    assert pricing["by_area"]["london_series"]["frame_implied_boardings"] > 0


def test_fuel_litres_audit_reads_the_vendored_prices_litres_and_obr_split() -> None:
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import fuel_litres_audit
    from microcosm.build.uk_runtime.ledger_fact_vendoring import vendored_rows

    stage = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    draws = pd.DataFrame(
        {"petrol_spending": [1000.0, 0.0, 500.0], "diesel_spending": [0.0, 300.0, 0.0]}
    )
    weights = np.array([2.0, 1.0, 1.0])

    audit = fuel_litres_audit(draws, weights=weights, stage=stage)

    assert audit is not None
    assert audit["period_value"] == 2024 and audit["fiscal_start"] == "2024-04-01"
    price = float(
        vendored_rows(
            "road_fuel_anchors.json",
            concept="desnz.road_fuel.annual_ulsp_pump_price",
            period_type="calendar_year",
            period_value=2024,
        )[0]["value"]
    )
    petrol = audit["fuels"]["petrol_spending"]
    assert petrol["weighted_spend_gbp"] == pytest.approx(2500.0)
    assert petrol["frame_litres"] == pytest.approx(2500.0 / (price / 100.0))
    hmrc = float(
        vendored_rows(
            "road_fuel_anchors.json",
            concept="hmrc.hydrocarbon_oils.total_petrol_quantity",
            fiscal_start="2024-04-01",
        )[0]["value"]
    )
    assert petrol["hmrc_litres_all_road_users"] == hmrc
    # OBR FY2024-25: cars GBP 14.4bn of GBP 24.7bn fuel duty.
    assert audit["obr_fuel_duty_receipts"]["cars_share"] == pytest.approx(
        14.4 / 24.7, abs=1e-3
    )
    # Each fuel's benchmark is its HMRC litres times the cars share of that
    # fuel's road use (DESNZ, by vehicle and fuel; PolicyEngine/chronicle#322).
    desnz = vendored_rows(
        "desnz_road_fuel_by_vehicle.json",
        concept="desnz.road_transport.fuel_consumption",
        period_type="calendar_year",
        period_value=2024,
        geography_id="K02000001",
    )
    petrol_rows = {
        r["dimensions"]["vehicle_type"]: float(r["value"])
        for r in desnz
        if r["dimensions"]["fuel"] == "petrol"
    }
    share = petrol_rows["cars"] / sum(petrol_rows.values())
    assert petrol["desnz_cars_share"] == pytest.approx(share)
    assert petrol["cars_litres_benchmark"] == pytest.approx(hmrc * share)
    assert petrol["frame_over_cars_benchmark"] == pytest.approx(
        petrol["frame_litres"] / petrol["cars_litres_benchmark"]
    )
    diesel = audit["fuels"]["diesel_spending"]
    # Diesel is mostly vans and lorries, so its cars share is far below petrol's.
    assert diesel["desnz_cars_share"] < petrol["desnz_cars_share"]
    assert set(audit["fuels"]) == {"petrol_spending", "diesel_spending"}
    assert audit["gated"] is False
    assert audit["per_fuel_ratio_basis"] == "desnz cars share of each fuel's road use"
    assert audit["frame_over_obr_uniform_cars_benchmark"] == pytest.approx(
        audit["frame_litres_total"]
        / (
            audit["obr_fuel_duty_receipts"]["cars_share"]
            * (hmrc + diesel["hmrc_litres_all_road_users"])
        )
    )

    class Stage:
        operations = ()

    assert fuel_litres_audit(draws, weights=weights, stage=Stage()) is None


def test_division_capture_compares_each_division_with_ons() -> None:
    """Frame divisions against Consumer Trends less what diaries miss (#1113)."""

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_COICOP_DIVISION_COLUMNS,
        division_capture,
    )
    from microcosm.build.uk_runtime.ledger_fact_vendoring import vendored_rows

    def ons(coicop: str, sheet: str, concept: str = "domestic") -> float:
        (row,) = vendored_rows(
            "ons_household_expenditure_facts.json",
            concept="ons.household_final_consumption_expenditure",
            period_type="calendar_year",
            period_value=2024,
            dimensions={
                "coicop": coicop,
                "source_sheet": sheet,
                "consumption_concept": concept,
                "price_basis": "current_prices",
                "seasonal_adjustment": "not_seasonally_adjusted",
            },
        )
        return float(row["value"])

    draws = pd.DataFrame(
        {column: [1.0e3, 2.0e3] for column in UK_LCFS_COICOP_DIVISION_COLUMNS}
    )
    weights = np.array([1.0e7, 5.0e6])

    capture = division_capture(draws, weights=weights, period_value=2024)

    frame = 1.0e3 * 1.0e7 + 2.0e3 * 5.0e6
    food = capture["divisions"]["food_and_non_alcoholic_beverages_consumption"]
    assert food["coicop"] == "01" and food["out_of_scope"] == {}
    assert food["published_domestic"] == ons("01", "0CN")
    assert food["capture"] == pytest.approx(frame / ons("01", "0CN"))
    housing = capture["divisions"]["housing_water_and_electricity_consumption"]
    assert housing["out_of_scope"] == {"04.2": ons("04.2", "04CN")}
    assert housing["survey_scope"] == pytest.approx(
        ons("04", "0CN") - ons("04.2", "04CN")
    )
    assert set(
        capture["divisions"]["alcohol_and_tobacco_consumption"]["out_of_scope"]
    ) == {"02.3"}
    assert set(capture["divisions"]["miscellaneous_consumption"]["out_of_scope"]) == {
        "12.6.1"
    }
    total = capture["total"]
    assert total["frame"] == pytest.approx(12 * frame)
    assert total["published_national"] == ons("NAT0", "0CN", "national")
    assert total["capture_national"] == pytest.approx(
        12 * frame / (total["published_national"] - total["out_of_scope"])
    )
    assert capture["gated"] is False
    assert "donor" not in food and "donor" not in total


def test_division_capture_reads_each_division_against_its_donor() -> None:
    """The frame over the donor it drew from, in all and per household (#1207)."""

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_COICOP_DIVISION_COLUMNS,
        division_capture,
    )

    draws = pd.DataFrame(
        {column: [1.0e3, 2.0e3] for column in UK_LCFS_COICOP_DIVISION_COLUMNS}
    )
    weights = np.array([1.0e7, 5.0e6])
    donor = pd.DataFrame(
        {column: [500.0, 1.5e3, 1.0e3] for column in UK_LCFS_COICOP_DIVISION_COLUMNS}
        | {"household_weight": [4.0e6, 6.0e6, 2.0e6]}
    )

    capture = division_capture(draws, weights=weights, period_value=2024, donor=donor)

    frame = 1.0e3 * 1.0e7 + 2.0e3 * 5.0e6
    donor_total = 500.0 * 4.0e6 + 1.5e3 * 6.0e6 + 1.0e3 * 2.0e6
    food = capture["divisions"]["food_and_non_alcoholic_beverages_consumption"]
    assert food["donor"] == pytest.approx(donor_total)
    assert food["frame_over_donor"] == pytest.approx(frame / donor_total)
    assert food["frame_over_donor_per_household"] == pytest.approx(
        (frame / 1.5e7) / (donor_total / 1.2e7)
    )
    total = capture["total"]
    assert total["donor"] == pytest.approx(12 * donor_total)
    assert total["frame_over_donor_per_household"] == pytest.approx(
        food["frame_over_donor_per_household"]
    )


def test_weighted_top_share_withholds_fewer_than_three_households() -> None:
    """The top spenders' share of a weighted total (microcosm#1278); a share
    resting on one or two households is "<3", as every receipt count."""

    from microcosm.build.uk_runtime.lcfs_consumption import weighted_top_share

    values = np.array([100.0] * 20 + [1.0] * 180)
    weights = np.ones(200)
    assert weighted_top_share(values, weights, fraction=0.10) == pytest.approx(
        2_000.0 / 2_180.0
    )
    # The top 1% of two hundred is two households.
    assert weighted_top_share(values, weights, fraction=0.01) == "<3"
    # Weight, not row count, sets the group: at double weight, eleven of the
    # top twenty households carry exactly a tenth of the 220 weight.
    heavy = np.where(values > 1.0, 2.0, 1.0)
    assert weighted_top_share(values, heavy, fraction=0.10) == pytest.approx(
        (11 * 2 * 100.0) / (20 * 2 * 100.0 + 180.0)
    )
    assert weighted_top_share(np.zeros(20), np.ones(20), fraction=0.5) is None
    with pytest.raises(ValueError, match="top fraction"):
        weighted_top_share(values, weights, fraction=0.0)


def test_weighted_top_shares_count_distinct_source_households() -> None:
    """A frame stacks copies of one source household, so the floor counts
    sources, not rows (microcosm#1306 review)."""

    from microcosm.build.uk_runtime.lcfs_consumption import (
        division_tail,
        weighted_top_shares,
    )

    values = np.array([100.0] * 12 + [1.0] * 188)
    weights = np.ones(200)
    # Two source households split into six copies each lead the frame.
    sources = np.array([1] * 6 + [2] * 6 + list(range(3, 191)))
    as_rows = weighted_top_shares(values, weights, fractions=(0.06,))
    assert as_rows[0.06] == pytest.approx(1_200.0 / 1_388.0)
    as_sources = weighted_top_shares(
        values, weights, fractions=(0.06,), sources=sources
    )
    assert as_sources[0.06] == "<3"
    tail = division_tail(values, weights, values, weights, frame_sources=sources)
    # Each top 10% is twenty rows, the twelve leaders and eight more: ten
    # sources on the frame and twenty on the donor (one row per household),
    # so both ship. The frame's top 1% is two copies of one source.
    assert tail["top_10_percent"]["donor"] == pytest.approx(1_208.0 / 1_388.0)
    assert tail["top_10_percent"]["frame"] == pytest.approx(1_208.0 / 1_388.0)
    assert tail["top_1_percent"]["frame"] == "<3"
    with pytest.raises(ValueError, match="align"):
        weighted_top_shares(values, weights, fractions=(0.1,), sources=sources[:5])


def test_weighted_top_shares_withhold_a_difference_of_one_or_two() -> None:
    """The top 1% leads the top 10%, so the two shares' difference is the
    spend of the households between them: a larger fraction adding one or
    two sources to a shipped smaller one is withheld (microcosm#1306 review)."""

    from microcosm.build.uk_runtime.lcfs_consumption import weighted_top_shares

    def shares(next_rows: int, next_weight: float) -> dict:
        values = np.array([100.0] * 10 + [50.0] * next_rows + [1.0] * 100)
        weights = np.array([10.0] * 10 + [next_weight] * next_rows + [90.0] * 100)
        return weighted_top_shares(values, weights, fractions=(0.01, 0.10))

    # Ten households carry the top 1% and two more the rest of the top 10%.
    two_more = shares(2, 450.0)
    assert two_more[0.01] == pytest.approx(10_000.0 / 64_000.0)
    assert two_more[0.10] == "<3"
    # Three more is enough.
    three_more = shares(3, 300.0)
    assert three_more[0.01] == pytest.approx(10_000.0 / 64_000.0)
    assert three_more[0.10] == pytest.approx(55_000.0 / 64_000.0)


def test_weighted_top_shares_withhold_a_thin_rest_and_count_spenders() -> None:
    """The receipt's total ships beside the shares, so total x (1 - share) is
    the spend outside the top group: a share is withheld when one or two
    sources spend anything outside it. The floors count spenders, so zero
    rows in a group lend it nothing (microcosm#1306 review)."""

    from microcosm.build.uk_runtime.lcfs_consumption import weighted_top_shares

    # Twenty leaders carry the top 10%; two others spend; 178 spend nothing.
    values = np.array([100.0] * 20 + [7.0] * 2 + [0.0] * 178)
    shares = weighted_top_shares(values, np.ones(200), fractions=(0.10,))
    assert shares[0.10] == "<3"
    # With three spenders outside it, the share ships.
    values = np.array([100.0] * 20 + [7.0] * 3 + [0.0] * 177)
    shares = weighted_top_shares(values, np.ones(200), fractions=(0.10,))
    assert shares[0.10] == pytest.approx(2_000.0 / 2_021.0)
    # A top group of twenty rows of which two spend rests on two spenders.
    values = np.array([100.0] * 2 + [0.0] * 198)
    shares = weighted_top_shares(values, np.ones(200), fractions=(0.10,))
    assert shares[0.10] == "<3"


def test_division_capture_counts_source_households_not_copies() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_COICOP_DIVISION_COLUMNS,
        division_capture,
    )

    # The twenty leaders are copies of two source households.
    frame_values = [100.0] * 20 + [1.0] * 180
    sources = [index // 10 for index in range(20)] + list(range(100, 280))
    draws = pd.DataFrame(
        {column: frame_values for column in UK_LCFS_COICOP_DIVISION_COLUMNS}
    )
    donor = pd.DataFrame(
        {column: [10.9] * 200 for column in UK_LCFS_COICOP_DIVISION_COLUMNS}
        | {"household_weight": [1.0] * 200}
    )
    column = "food_and_non_alcoholic_beverages_consumption"
    as_rows = division_capture(
        draws, weights=np.ones(200), period_value=2024, donor=donor
    )["divisions"][column]["tail"]["top_10_percent"]
    assert as_rows["frame"] == pytest.approx(2_000.0 / 2_180.0)
    as_sources = division_capture(
        draws, weights=np.ones(200), period_value=2024, donor=donor, sources=sources
    )["divisions"][column]["tail"]["top_10_percent"]
    assert as_sources["frame"] == "<3"
    assert as_sources["donor"] == pytest.approx(0.10)


def test_source_households_refuse_copies_without_their_sources() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import _source_households

    plain = pd.DataFrame({"household_id": [1, 2]})
    assert _source_households(plain) is None
    named = plain.assign(source_household_id=[7, 7])
    assert list(_source_households(named)) == [7, 7]
    for marker in (
        "household_support_clone_index",
        "household_is_high_value_support_copy",
        "high_value_support_copy_index",
    ):
        with pytest.raises(ValueError, match="source_household_id"):
            _source_households(plain.assign(**{marker: [0, 1]}))


def test_stage_transform_counts_source_households_in_its_receipts(
    monkeypatch,
) -> None:
    """The stage hands each frame row's source household to both receipts
    that floor counts (microcosm#1306 review)."""

    from microcosm.build.uk_runtime import lcfs_consumption as module

    synthetic = _synthetic_lcfs_stage(
        lambda n: {"source_household_id": np.arange(n) // 2}
    )
    seen = {}
    real_flag = module.fuel_flag_evidence

    def flag(*args, **kwargs):
        seen["fuel_flag"] = kwargs["sources"]
        return real_flag(*args, **kwargs)

    def capture(*args, **kwargs):
        seen["division_capture"] = kwargs["sources"]
        return {"available": False, "gated": False}

    # The capture runs only with the aging step, which needs the engine:
    # skip the donor aging and hand the capture its year directly.
    monkeypatch.setattr(module, "fuel_flag_evidence", flag)
    monkeypatch.setattr(module, "lcfs_donor_aging_plan", lambda stage: None)
    monkeypatch.setattr(
        module, "donor_aging_columns_view", lambda stage: {"to_period": 2024}
    )
    monkeypatch.setattr(module, "fuel_litres_audit", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "division_capture_or_reason", capture)
    synthetic.transform(synthetic.frame)
    expected = synthetic.frame.table("household")["source_household_id"].to_numpy()
    assert np.array_equal(seen["fuel_flag"], expected)
    assert np.array_equal(seen["division_capture"], expected)


def test_stage_stores_the_kwh_its_energy_spend_is_priced_from() -> None:
    """The stage keeps the rake's kWh beside the spend, for the energy
    dashboards: the local DESNZ targets' reading of the stored spend gives them
    back for every household, so the exported kWh and the targets agree."""

    from microcosm.build.uk_runtime.domestic_energy_targets import (
        household_energy_kwh,
        household_energy_prices,
    )
    from microcosm.build.uk_runtime.energy_pricing import ELECTRICITY_KWH, GAS_KWH

    synthetic = _synthetic_lcfs_stage()
    out = synthetic.transform(synthetic.frame).table("household")

    expected = household_energy_kwh(
        out["electricity_consumption"],
        out["gas_consumption"],
        region=out["region"].astype(str).to_numpy(),
        prices=household_energy_prices(),
    )
    for column in (ELECTRICITY_KWH, GAS_KWH):
        stored = out[column].to_numpy(dtype=float)
        assert (stored >= 0.0).all()
        np.testing.assert_allclose(stored, expected[column], rtol=1e-12, atol=1e-9)
    # A household is gas-connected exactly when it pays for gas, and the
    # synthetic frame has households on both sides.
    gas_kwh = out[GAS_KWH].to_numpy(dtype=float)
    assert np.array_equal(gas_kwh > 0, out["gas_consumption"].to_numpy() > 0)
    assert (gas_kwh > 0).any() and (gas_kwh == 0).any()


def test_division_capture_places_an_over_draw_in_the_tail() -> None:
    """The frame's top 10% hold far more of a division than the donor's do."""

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_COICOP_DIVISION_COLUMNS,
        division_capture,
    )

    frame_values = [100.0] * 20 + [1.0] * 180
    donor_values = [2_180.0 / 200.0] * 200
    draws = pd.DataFrame(
        {column: frame_values for column in UK_LCFS_COICOP_DIVISION_COLUMNS}
    )
    donor = pd.DataFrame(
        {column: donor_values for column in UK_LCFS_COICOP_DIVISION_COLUMNS}
        | {"household_weight": [1.0] * 200}
    )

    capture = division_capture(
        draws, weights=np.ones(200), period_value=2024, donor=donor
    )

    tail = capture["divisions"]["food_and_non_alcoholic_beverages_consumption"]["tail"]
    top_ten = tail["top_10_percent"]
    assert top_ten["frame"] == pytest.approx(2_000.0 / 2_180.0)
    assert top_ten["donor"] == pytest.approx(0.10)
    assert top_ten["frame_over_donor"] == pytest.approx(2_000.0 / 2_180.0 / 0.10)
    # Two households are the top 1% of two hundred: withheld on both sides.
    assert tail["top_1_percent"] == {
        "frame": "<3",
        "donor": "<3",
        "frame_over_donor": None,
    }
    assert "tail" not in capture["total"]


def test_published_fuels_sit_beside_the_donors_and_the_frames_draws() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import (
        published_fuels_beside_draws,
    )

    published = {
        "resource": "r",
        "classes": [
            {"coicop": "04.5.3", "column": "liquid_fuel_consumption", "value": 2.0e9},
            {"coicop": "04.5.4", "column": "solid_fuel_consumption", "value": 0.0},
        ],
        "total": 2.0e9,
    }
    beside = published_fuels_beside_draws(
        published,
        {"liquid_fuel_consumption": 1.5e9, "solid_fuel_consumption": 1.0e8},
        {"liquid_fuel_consumption": 1.8e9, "solid_fuel_consumption": 2.0e8},
    )
    liquid, solid = beside["classes"]
    assert liquid["donor_at_diary_prices"] == 1.5e9
    assert liquid["donor_over_published"] == pytest.approx(0.75)
    assert liquid["frame"] == 1.8e9
    assert liquid["frame_over_published"] == pytest.approx(0.9)
    # A published zero gives no ratio.
    assert solid["donor_over_published"] is None
    assert solid["frame_over_published"] is None
    assert beside["total"] == published["total"]
    # ONS's 04.5.3 leaves out the bottled gas the liquid column holds, so the
    # donor's figure is also given without it (Vahid's review of #1383, 8).
    assert "donor_bottled_gas_at_diary_prices" not in liquid
    with_gas = published_fuels_beside_draws(
        published,
        {
            "liquid_fuel_consumption": 1.5e9,
            "solid_fuel_consumption": 1.0e8,
            "bottled_gas": 5.0e8,
        },
        {"liquid_fuel_consumption": 1.8e9, "solid_fuel_consumption": 2.0e8},
    )
    liquid, solid = with_gas["classes"]
    assert liquid["donor_bottled_gas_at_diary_prices"] == 5.0e8
    assert liquid["donor_without_bottled_gas_over_published"] == pytest.approx(0.5)
    assert "04.5.2" in liquid["concept_note"]
    assert "donor_bottled_gas_at_diary_prices" not in solid


def test_the_heating_fuels_are_the_declared_diary_parts() -> None:
    """Each fuel column's parts, pinned (Vahid's review of #1383, nit 20).

    Liquid holds oil and paraffin with bottled gas (María's ruling of
    2026-10-22); solid holds coal, coke, wood and peat; hot water, steam and
    ice (c45511) stays in the housing remainder.
    """

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_BOTTLED_GAS_PARTS,
        UK_LCFS_FUEL_PARTS,
        UK_LCFS_OTHER_FUEL_PARTS,
    )

    assert dict(UK_LCFS_FUEL_PARTS) == {
        "liquid_fuel_consumption": ("b017", "c45312", "b018", "c45222"),
        "solid_fuel_consumption": ("c45411", "c45412"),
    }
    assert UK_LCFS_BOTTLED_GAS_PARTS == ("b018", "c45222")
    assert set(UK_LCFS_BOTTLED_GAS_PARTS) <= set(
        UK_LCFS_FUEL_PARTS["liquid_fuel_consumption"]
    )
    drawn = {code for codes in UK_LCFS_FUEL_PARTS.values() for code in codes}
    assert set(UK_LCFS_OTHER_FUEL_PARTS) - drawn == {"c45511"}


def test_report_only_diagnostics_fail_closed_on_ambiguous_rows(monkeypatch) -> None:
    """A duplicate or ambiguous vendored row is a data fault, not a missing year
    (the #1167 re-review): it raises a plain ValueError that nothing records."""

    from microcosm.build.uk_runtime import lcfs_consumption as module
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_COICOP_DIVISION_COLUMNS,
        DiagnosticUnavailableError,
        desnz_cars_share_by_fuel,
        division_capture_or_reason,
    )

    draws = pd.DataFrame(
        {column: [1.0e3, 2.0e3] for column in UK_LCFS_COICOP_DIVISION_COLUMNS}
    )
    weights = np.array([1.0e7, 5.0e6])
    real = module.vendored_rows

    def doubled(*args, **kwargs):
        rows = list(real(*args, **kwargs))
        return rows + rows

    monkeypatch.setattr(module, "vendored_rows", doubled)
    with pytest.raises(ValueError, match="expected one") as error:
        division_capture_or_reason(draws, weights=weights, period_value=2024)
    assert not isinstance(error.value, DiagnosticUnavailableError)
    with pytest.raises(ValueError, match="duplicate") as error:
        desnz_cars_share_by_fuel(2024)
    assert not isinstance(error.value, DiagnosticUnavailableError)


def test_report_only_diagnostics_record_a_missing_year_and_do_not_raise(
    monkeypatch,
) -> None:
    """A report-only block says why it has no figures; it never stops a build."""

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime import lcfs_consumption as module
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_COICOP_DIVISION_COLUMNS,
        DiagnosticUnavailableError,
        desnz_cars_share_by_fuel,
        division_capture,
        division_capture_or_reason,
        fuel_litres_audit,
    )

    draws = pd.DataFrame(
        {column: [1.0e3, 2.0e3] for column in UK_LCFS_COICOP_DIVISION_COLUMNS}
    )
    weights = np.array([1.0e7, 5.0e6])
    # No Consumer Trends row is vendored for 2031.
    with pytest.raises(DiagnosticUnavailableError, match="row for 2031"):
        division_capture(draws, weights=weights, period_value=2031)
    recorded = division_capture_or_reason(draws, weights=weights, period_value=2031)
    assert recorded["available"] is False and recorded["gated"] is False
    assert "row for 2031" in recorded["reason"]
    assert "divisions" not in recorded
    assert "available" not in division_capture_or_reason(
        draws, weights=weights, period_value=2024
    )

    # DESNZ's vehicle split is vendored for 2022 to 2024 only.
    with pytest.raises(DiagnosticUnavailableError, match="cars row"):
        desnz_cars_share_by_fuel(2031)

    def no_split(period_value: int):
        raise DiagnosticUnavailableError(f"no cars row for {period_value}.")

    monkeypatch.setattr(module, "desnz_cars_share_by_fuel", no_split)
    stage = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    fuel = pd.DataFrame(
        {"petrol_spending": [1500.0, 0.0], "diesel_spending": [0.0, 1200.0]}
    )
    audit = fuel_litres_audit(fuel, weights=weights, stage=stage)
    # The audit falls back to the OBR cars share on both fuels and says so.
    assert audit["per_fuel_ratio_basis"] == (
        "uniform cars share, not a per-fuel benchmark"
    )
    assert "no cars row" in audit["cars_share_unavailable"]
    petrol = audit["fuels"]["petrol_spending"]
    assert "desnz_cars_share" not in petrol
    assert petrol["cars_litres_benchmark"] == pytest.approx(
        petrol["hmrc_litres_all_road_users"]
        * audit["obr_fuel_duty_receipts"]["cars_share"]
    )
    assert audit["frame_over_cars_benchmark"] == pytest.approx(
        audit["frame_over_obr_uniform_cars_benchmark"]
    )


def test_road_fuel_level_reads_the_vendored_ons_row() -> None:
    """The declared level is ONS 07.2.2 for 2024 less the other-fuels share (#1113)."""

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        road_fuel_level,
        road_fuel_level_operation,
    )
    from microcosm.build.uk_runtime.ledger_fact_vendoring import vendored_rows

    stage = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    declared = road_fuel_level_operation(stage)
    assert declared is not None
    kinds = [operation.kind for operation in stage.operations]
    assert kinds.index("redraw_zero_road_fuel") == kinds.index("zero_when_false") + 1
    assert kinds.index("level_road_fuel") == kinds.index("redraw_zero_road_fuel") + 1

    level = road_fuel_level(declared, other_fuels_share=0.004)

    (row,) = vendored_rows(
        "ons_household_expenditure_facts.json",
        concept="ons.household_expenditure.personal_transport_fuels_lubricants",
        period_type="calendar_year",
        period_value=2024,
        geography_id="K02000001",
        dimensions={"coicop": "07.2.2", "frequency": "annual"},
    )
    assert level.published == float(row["value"])
    assert level.level == pytest.approx(float(row["value"]) * 0.996)
    assert level.receipt["source_record_id"] == row["source_record_id"]
    assert level.receipt["columns"] == ["petrol_spending", "diesel_spending"]
    assert level.receipt["other_fuels_codes"] == ["c72213"]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"columns": ["petrol_spending"]}, "must level"),
        ({"resource": "road_fuel_anchors.json"}, "must read"),
        ({"other_fuels_rule": "none"}, "unsupported"),
        ({"other_fuels_codes": ["c72213", "c72214"]}, "other_fuels_codes"),
        ({"period_type": "fiscal_year"}, "calendar-year"),
        ({"period_value": 2019}, "expected one"),
    ],
)
def test_road_fuel_level_refuses_a_wrong_declaration(change, match) -> None:
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        road_fuel_level,
        road_fuel_level_operation,
    )

    declared = road_fuel_level_operation(
        load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    )
    with pytest.raises(ValueError, match=match):
        road_fuel_level({**declared, **change}, other_fuels_share=0.0)


def test_road_fuel_level_refuses_a_share_outside_the_unit_interval() -> None:
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        road_fuel_level,
        road_fuel_level_operation,
    )

    declared = road_fuel_level_operation(
        load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    )
    for share in (-0.01, 1.0):
        with pytest.raises(ValueError, match="outside"):
            road_fuel_level(declared, other_fuels_share=share)


def test_level_road_fuel_scales_both_fuels_by_one_factor() -> None:
    """One factor: the prior-weighted total is the level and the mix is kept."""

    from microcosm.build.uk_runtime.lcfs_consumption import (
        RoadFuelLevel,
        level_road_fuel,
    )

    draws = pd.DataFrame(
        {
            "petrol_spending": [1000.0, 0.0, 500.0, 0.0],
            "diesel_spending": [0.0, 300.0, 250.0, 0.0],
            "food_consumption": [1.0, 2.0, 3.0, 4.0],
        }
    )
    weights = np.array([2.0, 1.0, 1.0, 5.0])
    level = RoadFuelLevel(5000.0, 0.02, {"operation": "level_road_fuel"})

    levelled, receipt = level_road_fuel(draws, level=level, weights=weights)

    before = 2.0 * 1000.0 + 300.0 + 750.0
    assert receipt["frame_before"] == pytest.approx(before)
    assert receipt["factor"] == pytest.approx(4900.0 / before)
    assert receipt["frame_after"] == pytest.approx(4900.0)
    np.testing.assert_allclose(
        levelled[["petrol_spending", "diesel_spending"]].to_numpy(),
        draws[["petrol_spending", "diesel_spending"]].to_numpy() * receipt["factor"],
    )
    assert receipt["petrol_share_of_level"] == pytest.approx(2500.0 / before)
    assert levelled["food_consumption"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert levelled.loc[3, ["petrol_spending", "diesel_spending"]].tolist() == [
        0.0,
        0.0,
    ]
    with pytest.raises(ValueError, match="no road-fuel spend"):
        level_road_fuel(draws * 0.0, level=level, weights=weights)


def _nts_car_rows(**columns) -> pd.DataFrame:
    """NTS cars as ``nts_cars`` returns them: lower-cased columns, one row a car."""

    base = {
        "householdid": 1,
        "surveyyear": 2024,
        "vehtype_b03id": 1,
        "carown_b01id": 1,
        "vehproptypets_b01id": 1,
        "vehco2bands_b01id": 5,
        "vehanmileage": 5000.0,
        "vehcommile": 0.0,
        "vehprimile": 5000.0,
        "w3": 1.0,
        "hhincqisengts_b01id": 1,
    }
    length = max(len(value) for value in columns.values())
    return pd.DataFrame(
        {key: columns.get(key, [value] * length) for key, value in base.items()}
    )


def test_nts_cars_keeps_the_declared_cars_with_their_households() -> None:
    """microcosm#1095 B3: 2022-2024's cars and four-by-fours, at W3 and the fifth."""

    from microcosm.build.uk_runtime.lcfs_consumption import nts_cars

    vehicle = pd.DataFrame(
        {
            "HouseholdID": [1, 1, 2, 3, 4],
            "SurveyYear": [2022, 2024, 2023, 2019, 2024],
            "VehType_B03ID": [1, 3, 2, 1, 1],
            "CarOwn_B01ID": [1, 2, 1, 1, 1],
            "VehPropTypeTS_B01ID": [1, 2, 1, 1, 3],
            "VehCO2Bands_B01ID": [5, 1, 3, 2, 1],
            "VehAnMileage": [5000, 8000, 3000, 4000, 6000],
            "VehComMile": [1000, 0, 0, 0, 0],
            "VehPriMile": [3500, 2000, 3000, 4000, 6000],
            "VehCO2Tax2008_B01ID": [3, 1, 2, 1, 1],
            "EngineCap": [1400, 2000, 125, 1600, 0],
            "VehAge_B01ID": [6, 2, 12, 9, 3],
        }
    )
    household = pd.DataFrame(
        {
            "HouseholdID": [1, 2, 3, 4],
            "W3": [1.5, 2.0, 1.0, 0.5],
            "HHIncQISEngTS_B01ID": [1, 2, 3, 5],
        }
    )

    cars = nts_cars(vehicle, household)

    # The motorcycle (type 2) and the 2019 car are left out.
    assert cars["householdid"].tolist() == [1, 1, 4]
    assert cars["w3"].tolist() == [1.5, 1.5, 0.5]
    assert cars["hhincqisengts_b01id"].tolist() == [1, 1, 5]
    with pytest.raises(ValueError, match="positive interview weight"):
        nts_cars(vehicle, household.assign(W3=[1.5, 2.0, 1.0, 0.0]))
    with pytest.raises(pd.errors.MergeError):
        nts_cars(vehicle, pd.concat([household, household.iloc[:1]]))
    with pytest.raises(ValueError, match="required column"):
        nts_cars(vehicle.drop(columns="VehPriMile"), household)


def _graded_cars() -> pd.DataFrame:
    """Twenty kept, linked cars a fifth, 2q of them zero-emission in fifth q."""

    fifth = np.repeat(np.arange(1, 6), 20)
    position = np.tile(np.arange(20), 5)
    cars = _nts_car_rows(
        hhincqisengts_b01id=fifth.tolist(),
        vehco2bands_b01id=np.where(position < 2 * fifth, 1, 6).tolist(),
    )
    # Neither a company car, a car with no linked band nor one of unknown
    # fifth counts, zero-emission or not.
    extra = _nts_car_rows(
        hhincqisengts_b01id=[1, 1, -8],
        carown_b01id=[2, 1, 1],
        vehco2bands_b01id=[1, -8, 1],
    )
    return pd.concat([cars, extra], ignore_index=True)


def test_zero_emission_relative_risks_grade_kept_linked_cars_by_fifth() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import (
        zero_emission_relative_risks,
    )

    risks, receipt = zero_emission_relative_risks(_graded_cars(), minimum_cars=2)

    # Fifth q's share is q / 10 against 0.3 overall.
    assert risks == pytest.approx({q: q / 3 for q in range(1, 6)})
    assert receipt["zero_emission_share"] == pytest.approx(0.3)
    assert receipt["fifths"] == [[1], [2], [3], [4], [5]]
    assert receipt["zero_emission_cars"] == {
        "1": "<3",
        "2": "3-9",
        "3": "3-9",
        "4": "3-9",
        "5": "10-29",
    }
    assert receipt["linked_share"] == pytest.approx(100 / 101)
    # Weights count: a heavier fifth-5 zero-emission car lifts that fifth.
    heavier = _graded_cars()
    heavier.loc[80, "w3"] = 11.0
    lifted, _ = zero_emission_relative_risks(heavier, minimum_cars=2)
    assert lifted[5] > risks[5]
    with pytest.raises(ValueError, match="no zero-emission car"):
        zero_emission_relative_risks(
            _graded_cars().assign(vehco2bands_b01id=6), minimum_cars=2
        )


def test_zero_emission_relative_risks_pool_a_thin_fifth_with_its_neighbour() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import (
        zero_emission_relative_risks,
    )

    risks, receipt = zero_emission_relative_risks(_graded_cars(), minimum_cars=5)

    # Fifth 1 (two cars) pools toward the middle with fifth 2 (four): 6 of 40.
    assert receipt["fifths"] == [[1, 2], [3], [4], [5]]
    assert risks[1] == risks[2] == pytest.approx(0.15 / 0.3)
    assert risks[3] == pytest.approx(1.0)
    assert set(receipt["zero_emission_cars"]) == {"1+2", "3", "4", "5"}
    with pytest.raises(ValueError, match="fewer than 31"):
        zero_emission_relative_risks(_graded_cars(), minimum_cars=31)


def test_frame_income_quintiles_rank_equivalised_income_at_household_weight() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import frame_income_quintiles

    income = np.arange(10.0, 101.0, 10.0)
    assert frame_income_quintiles(income, np.ones(10), np.ones(10)).tolist() == [
        1,
        1,
        2,
        2,
        3,
        3,
        4,
        4,
        5,
        5,
    ]
    # The scale divides: the top earner, ten strong, ranks lowest.
    scale = np.ones(10)
    scale[-1] = 10.0
    assert frame_income_quintiles(income, scale, np.ones(10))[-1] == 1
    # Weights move the cut points: the lowest household holding half the
    # weight fills the bottom two fifths alone.
    weights = np.ones(10)
    weights[0] = 9.0
    assert frame_income_quintiles(income, np.ones(10), weights)[1] == 3
    with pytest.raises(ValueError, match="positive equivalence scale"):
        frame_income_quintiles(income, np.zeros(10), np.ones(10))


def test_zero_emission_share_by_household_keeps_the_national_share_over_the_cars() -> (
    None
):
    from microcosm.build.uk_runtime.lcfs_consumption import (
        zero_emission_share_by_household,
    )

    risks = {1: 0.5, 2: 1.0, 3: 1.0, 4: 1.5, 5: 2.0}
    vehicles = np.array([1, 2, 1, 1, 1, 0])
    weights = np.array([1.0, 1.0, 3.0, 1.0, 2.0, 5.0])
    share, receipt = zero_emission_share_by_household(
        0.04, risks, [1, 2, 3, 4, 5, 5], vehicles=vehicles, weights=weights
    )

    cars = weights * vehicles
    assert np.average(share, weights=cars) == pytest.approx(0.04)
    assert share[4] / share[0] == pytest.approx(4.0)
    assert receipt["national_share"] == 0.04
    assert sum(receipt["frame_car_share_by_fifth"].values()) == pytest.approx(1.0)
    assert receipt["share_by_fifth"]["5"] == pytest.approx(share[4])
    with pytest.raises(ValueError, match="outside"):
        zero_emission_share_by_household(
            0.9, risks, [1, 2, 3, 4, 5, 5], vehicles=vehicles, weights=weights
        )
    with pytest.raises(ValueError, match="no vehicles"):
        zero_emission_share_by_household(
            0.04, risks, [1] * 6, vehicles=np.zeros(6), weights=weights
        )


def test_fuel_flag_by_income_keeps_the_uniforms_and_moves_only_the_threshold() -> None:
    """microcosm#1095 B3 (J2): the household's own share replaces 1 - rate."""

    ids = np.arange(1, 2_001)
    vehicles = np.tile([0, 1, 2, 3], 500)
    frame = uk_national_frame(
        person=pd.DataFrame(
            {"person_id": ids, "person_benunit_id": ids, "person_household_id": ids}
        ),
        benunit=pd.DataFrame({"benunit_id": ids}),
        household=pd.DataFrame(
            {
                "household_id": ids,
                "household_weight": np.ones(len(ids)),
                "num_vehicles": vehicles,
            }
        ),
        time_period="2024",
    )
    rate = 0.7
    flat = assign_recipient_has_fuel(frame, rate=rate, seed=0)
    same = assign_recipient_has_fuel(
        frame, rate=rate, seed=0, zero_emission_share=np.full(len(ids), 1.0 - rate)
    )
    assert same.tolist() == flat.tolist()
    # A higher zero-emission share only ever turns a flag off.
    higher = assign_recipient_has_fuel(
        frame, rate=rate, seed=0, zero_emission_share=np.full(len(ids), 0.5)
    )
    assert not bool((higher & ~flat).any())
    assert higher.sum() < flat.sum()
    for bad in (np.full(len(ids) - 1, 0.3), np.full(len(ids), 1.0)):
        with pytest.raises(ValueError, match="one share in"):
            assign_recipient_has_fuel(frame, rate=rate, seed=0, zero_emission_share=bad)


def test_household_paid_shares_count_kept_cars_private_and_commuting_miles() -> None:
    """microcosm#1095 B3 (K): business and company-car miles are not household-paid."""

    from microcosm.build.uk_runtime.lcfs_consumption import (
        household_paid_road_fuel_shares,
    )

    cars = _nts_car_rows(
        carown_b01id=[1, 2, 1, 1, -8, 1],
        vehproptypets_b01id=[1, 1, 1, 2, 2, 2],
        vehanmileage=[10000.0, 10000.0, np.nan, 20000.0, 5000.0, 1000.0],
        vehcommile=[2000.0, 1000.0, 0.0, 5000.0, 0.0, np.nan],
        vehprimile=[6000.0, 5000.0, 0.0, 10000.0, 5000.0, np.nan],
        w3=[1.0, 1.0, 1.0, 2.0, 1.0, 1.0],
    )

    shares, receipt = household_paid_road_fuel_shares(cars)

    # Petrol: 8,000 of the kept car's 10,000 miles, none of the company
    # car's 10,000; the car with no annual miles is left out. Diesel: the
    # kept car's 15,000 of 20,000; a car kept by neither, and a car whose
    # miles are not split (blanks, never zeros), are left out.
    assert shares == pytest.approx({"petrol_spending": 0.4, "diesel_spending": 0.75})
    petrol = receipt["fuels"]["petrol_spending"]
    assert petrol["company_car_share_of_miles"] == pytest.approx(0.5)
    assert receipt["fuels"]["diesel_spending"]["company_car_share_of_miles"] == 0.0
    assert receipt["survey_years"] == [2022, 2023, 2024]
    with pytest.raises(ValueError, match="no diesel_spending miles"):
        household_paid_road_fuel_shares(cars.assign(vehproptypets_b01id=1))


def test_road_fuel_household_mix_weights_cars_litres_by_paid_share_and_price() -> None:
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        _road_fuel_prices_and_litres,
        desnz_cars_share_by_fuel,
        donor_aging_columns_view,
        road_fuel_household_mix,
    )

    stage = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    uprating = donor_aging_columns_view(stage)
    terms = _road_fuel_prices_and_litres(
        uprating, columns=("petrol_spending", "diesel_spending")
    )
    cars = desnz_cars_share_by_fuel(int(uprating["to_period"]))
    spend = {
        column: terms[column]["hmrc_litres_all_road_users"]
        * cars[fuel]["cars_share"]
        * terms[column]["price_pence_per_litre"]
        for column, fuel in (
            ("petrol_spending", "petrol"),
            ("diesel_spending", "diesel"),
        )
    }

    whole, receipt = road_fuel_household_mix(
        stage, {"petrol_spending": 1.0, "diesel_spending": 1.0}
    )
    total = sum(spend.values())
    assert whole == pytest.approx({key: value / total for key, value in spend.items()})
    assert receipt["rule"] == "household_paid_litres"
    assert receipt["period_value"] == 2024
    half, _ = road_fuel_household_mix(
        stage, {"petrol_spending": 1.0, "diesel_spending": 0.5}
    )
    assert half["diesel_spending"] == pytest.approx(
        0.5
        * spend["diesel_spending"]
        / (spend["petrol_spending"] + 0.5 * spend["diesel_spending"])
    )
    for share in (0.0, 1.2):
        with pytest.raises(ValueError, match="outside"):
            road_fuel_household_mix(
                stage, {"petrol_spending": share, "diesel_spending": 1.0}
            )


def test_level_road_fuel_levels_each_fuel_to_its_household_share() -> None:
    """microcosm#1095 B3 (K): the level stays; each fuel takes its share of it."""

    from microcosm.build.uk_runtime.lcfs_consumption import (
        RoadFuelLevel,
        level_road_fuel,
    )

    draws = pd.DataFrame(
        {
            "petrol_spending": [1000.0, 0.0, 500.0, 0.0],
            "diesel_spending": [0.0, 300.0, 250.0, 0.0],
        }
    )
    weights = np.array([2.0, 1.0, 1.0, 5.0])
    level = RoadFuelLevel(5000.0, 0.02, {"operation": "level_road_fuel"})
    mix = {"petrol_spending": 0.6, "diesel_spending": 0.4}

    levelled, receipt = level_road_fuel(
        draws, level=level, weights=weights, mix=mix, mix_receipt={"rule": "r"}
    )

    after = levelled.to_numpy() * weights[:, None]
    assert after[:, 0].sum() == pytest.approx(4900.0 * 0.6)
    assert after[:, 1].sum() == pytest.approx(4900.0 * 0.4)
    assert receipt["frame_after"] == pytest.approx(4900.0)
    assert receipt["petrol_share_of_level"] == pytest.approx(0.6)
    assert receipt["factor"] == pytest.approx(4900.0 / 3050.0)
    # Each fuel keeps every household's relative spend.
    assert levelled.loc[0, "petrol_spending"] == pytest.approx(
        2.0 * levelled.loc[2, "petrol_spending"]
    )
    assert receipt["mix"]["rule"] == "r"
    assert receipt["mix"]["drawn_mix"]["petrol_spending"] == pytest.approx(2500 / 3050)
    assert receipt["mix"]["frame_after"]["diesel_spending"] == pytest.approx(1960.0)
    assert receipt["mix"]["factors"]["diesel_spending"] == pytest.approx(1960.0 / 550.0)
    with pytest.raises(ValueError, match="diesel_spending"):
        level_road_fuel(
            draws.assign(diesel_spending=0.0), level=level, weights=weights, mix=mix
        )


def test_road_fuel_level_refuses_a_wrong_mix_declaration() -> None:
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        road_fuel_level,
        road_fuel_level_operation,
    )

    declared = road_fuel_level_operation(
        load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    )
    assert declared["mix_rule"] == "household_paid_litres"
    assert road_fuel_level(declared, other_fuels_share=0.0).receipt["mix_rule"] == (
        "household_paid_litres"
    )
    with pytest.raises(ValueError, match="unsupported level_road_fuel mix_rule"):
        road_fuel_level({**declared, "mix_rule": "diary"}, other_fuels_share=0.0)
    cars = {**declared["nts_cars"], "survey_years": [2023, 2024]}
    with pytest.raises(ValueError, match="nts_cars must declare"):
        road_fuel_level({**declared, "nts_cars": cars}, other_fuels_share=0.0)


def test_other_road_fuel_share_is_the_donor_weighted_c72213_share() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import (
        lcfs_other_road_fuel_share,
    )

    donor = pd.DataFrame(
        {
            "CAL_WEIGHT_ANNUAL": [1.0, 3.0],
            "C72211": [10.0, 0.0],
            "C72212": [0.0, 5.0],
            "C72213": [1.0, 0.0],
        }
    )
    assert lcfs_other_road_fuel_share(donor) == pytest.approx(1.0 / 26.0)
    # A refund netting a diary line below zero is floored, as on the donor.
    refunded = donor.assign(C72213=[1.0, -4.0])
    assert lcfs_other_road_fuel_share(refunded) == pytest.approx(1.0 / 26.0)
    with pytest.raises(ValueError, match="no COICOP 07.2.2"):
        lcfs_other_road_fuel_share(donor.assign(C72211=0.0, C72212=0.0, C72213=0.0))
    with pytest.raises(ValueError, match="c72213"):
        lcfs_other_road_fuel_share(donor.drop(columns="C72213"))


def test_road_fuel_level_is_a_no_op_when_undeclared() -> None:
    import dataclasses

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import lcfs_road_fuel_level

    committed = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    stage = dataclasses.replace(
        committed,
        operations=tuple(
            operation
            for operation in committed.operations
            if operation.kind != "level_road_fuel"
        ),
    )
    draws = pd.DataFrame({"petrol_spending": [1.0], "diesel_spending": [2.0]})

    levelled, receipt = lcfs_road_fuel_level(
        stage, draws, weights=[1.0], lcfs_household=pd.DataFrame()
    )

    assert receipt is None and levelled is draws


_ROAD_FUEL = ["petrol_spending", "diesel_spending"]


def _road_fuel_sides(
    seed: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """A donor with none, petrol, diesel and both, and zeroed recipient draws."""

    rng = np.random.default_rng(seed)

    def side(n: int) -> pd.DataFrame:
        rows = np.arange(n)
        return pd.DataFrame(
            {
                "household_adult_count": 1 + rows % 3,
                "household_child_count": rows % 2,
                "region": np.array(["LONDON", "WALES", "SCOTLAND"])[rows % 3],
                "employment_income": rng.uniform(0.0, 5e4, n),
                "self_employment_income": rng.uniform(0.0, 5e3, n),
                "private_pension_income": rng.uniform(0.0, 1e4, n),
                "hbai_household_net_income": rng.uniform(1e4, 6e4, n),
                "tenure_type": np.array(["OWNED_OUTRIGHT", "RENT_PRIVATELY"])[rows % 2],
                "accommodation_type": np.array(["FLAT", "HOUSE_DETACHED"])[rows % 2],
                "num_vehicles": rows % 3,
            }
        )

    donor = side(200)
    kind = np.arange(200) % 4
    donor["petrol_spending"] = np.where(kind % 2 == 1, rng.uniform(300, 2e3, 200), 0.0)
    donor["diesel_spending"] = np.where(kind >= 2, rng.uniform(300, 2e3, 200), 0.0)
    donor["household_weight"] = rng.uniform(500.0, 2000.0, 200)
    recipient = side(40)
    recipient["has_fuel_consumption"] = recipient["num_vehicles"].to_numpy() > 0
    rows = np.arange(40)
    draws = pd.DataFrame(
        {
            "petrol_spending": np.where(rows % 4 == 1, 800.0, 0.0),
            "diesel_spending": np.where(rows % 4 == 2, 600.0, 0.0),
            "food_and_non_alcoholic_beverages_consumption": 1.0 + rows,
        }
    )
    draws.loc[~recipient["has_fuel_consumption"], _ROAD_FUEL] = 0.0
    return donor, recipient, draws


def _redraw_declaration() -> dict:
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        road_fuel_incidence_operation,
    )

    declared = road_fuel_incidence_operation(
        load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    )
    assert declared is not None
    return {**declared, "n_estimators": 10}


def test_redraw_gives_every_flagged_household_road_fuel() -> None:
    """Zero draws among flagged households come from the positive-fuel donors (#1113)."""

    from microcosm.build.uk_runtime.lcfs_consumption import redraw_zero_road_fuel

    donor, recipient, draws = _road_fuel_sides()
    flagged = recipient["has_fuel_consumption"].to_numpy(dtype=bool)
    weights = np.linspace(1.0, 2.0, 40)

    result = redraw_zero_road_fuel(
        draws,
        donor=donor,
        recipient=recipient,
        flagged=flagged,
        household_ids=np.arange(101, 141),
        weights=weights,
        parameters=_redraw_declaration(),
    )

    before = draws[_ROAD_FUEL].to_numpy()
    after = result.draws[_ROAD_FUEL].to_numpy()
    zero = flagged & (before.sum(axis=1) == 0)
    assert zero.sum() > 0
    assert (after.sum(axis=1)[flagged] > 0).all()
    assert (after.sum(axis=1)[~flagged] == 0).all() and (after >= 0).all()
    np.testing.assert_array_equal(after[~zero], before[~zero])
    donor_total = donor[_ROAD_FUEL].to_numpy().sum(axis=1)
    assert after.sum(axis=1)[zero].max() <= donor_total.max() + 1e-9
    assert result.draws["food_and_non_alcoholic_beverages_consumption"].equals(
        draws["food_and_non_alcoholic_beverages_consumption"]
    )
    receipt = result.receipt
    assert receipt["flagged_zero_before"] == int(zero.sum())
    assert receipt["flagged_zero_after"] == 0 and receipt["unflagged_with_fuel"] == 0
    assert receipt["flagged_zero_share_before"] == pytest.approx(
        weights[zero].sum() / weights[flagged].sum()
    )
    assert receipt["training_rows"] == int((donor_total > 0).sum())
    assert receipt["regimes"] == {
        "road_fuel_total": "positive_only",
        "petrol_share_of_road_fuel": "zero_inflated_positive",
    }
    assert receipt["mean_positive_before"] == pytest.approx(
        weights[flagged & ~zero]
        @ before.sum(axis=1)[flagged & ~zero]
        / weights[flagged & ~zero].sum()
    )
    assert receipt["weighted_total_after"] == pytest.approx(weights @ after.sum(axis=1))
    assert [record.fit_name for record in result.fit_weight_records] == [
        "uk_lcfs_2024_25_consumption:road_fuel_total",
        "uk_lcfs_2024_25_consumption:petrol_share_of_road_fuel",
    ]


def test_redraw_is_keyed_on_household_identity_not_row_order() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import redraw_zero_road_fuel

    donor, recipient, draws = _road_fuel_sides()
    flagged = recipient["has_fuel_consumption"].to_numpy(dtype=bool)
    ids = np.arange(101, 141)
    weights = np.linspace(1.0, 2.0, 40)
    parameters = _redraw_declaration()
    base = redraw_zero_road_fuel(
        draws,
        donor=donor,
        recipient=recipient,
        flagged=flagged,
        household_ids=ids,
        weights=weights,
        parameters=parameters,
    )
    order = np.random.default_rng(0).permutation(40)

    shuffled = redraw_zero_road_fuel(
        draws.iloc[order].reset_index(drop=True),
        donor=donor,
        recipient=recipient.iloc[order].reset_index(drop=True),
        flagged=flagged[order],
        household_ids=ids[order],
        weights=weights[order],
        parameters=parameters,
    )

    np.testing.assert_allclose(
        shuffled.draws[_ROAD_FUEL].to_numpy(),
        base.draws[_ROAD_FUEL].to_numpy()[order],
    )


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"columns": ["petrol_spending"]}, "must redraw"),
        ({"flag": "num_vehicles"}, "has_fuel_consumption"),
        ({"rule": "zero_inflated"}, "unsupported"),
        ({"seed": "0"}, "integer seed"),
        ({"salt": ""}, "salt"),
    ],
)
def test_redraw_refuses_a_wrong_declaration(change, match) -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import redraw_zero_road_fuel

    donor, recipient, draws = _road_fuel_sides()
    with pytest.raises(ValueError, match=match):
        redraw_zero_road_fuel(
            draws,
            donor=donor,
            recipient=recipient,
            flagged=recipient["has_fuel_consumption"].to_numpy(dtype=bool),
            household_ids=np.arange(40),
            weights=np.ones(40),
            parameters={**_redraw_declaration(), **change},
        )


def test_redraw_is_a_no_op_when_undeclared() -> None:
    import dataclasses

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import lcfs_road_fuel_incidence

    committed = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    stage = dataclasses.replace(
        committed,
        operations=tuple(
            operation
            for operation in committed.operations
            if operation.kind != "redraw_zero_road_fuel"
        ),
    )
    donor, recipient, draws = _road_fuel_sides()

    result = lcfs_road_fuel_incidence(
        stage,
        draws,
        donor=donor,
        recipient=recipient,
        household_ids=np.arange(40),
        weights=np.ones(40),
    )

    assert result.draws is draws and result.receipt is None
    assert result.fit_weight_records == ()


#: Donor support wide enough that no recomposed total is held at its maximum.
_WIDE_RECOMPOSE_SUPPORT = {
    "housing_water_and_electricity_consumption": (0.0, 1e9),
    "transport_consumption": (0.0, 1e9),
}


def _recompose_declaration(*, levelled: bool = False) -> dict:
    """The packaged declaration; without its division levelling unless asked."""

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        recompose_from_remainder_operation,
    )

    declared = recompose_from_remainder_operation(
        load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    )
    assert declared is not None
    assert "level_division_excess" in declared
    if not levelled:
        declared = {
            key: value
            for key, value in declared.items()
            if key != "level_division_excess"
        }
    return declared


def test_division_excess_factors_bring_only_the_over_drawn_to_the_shared_ratio() -> (
    None
):
    """María's rulings of 2026-10-23 and 2026-10-24 (microcosm#1278).

    A division above the shared ratio of the drawn spend comes down to it;
    none other moves, and the shared ratio is measured once. Housing's
    levelled parts are no over-draw (Vahid's review of #1383, item 9): its
    remainder is set against the donor's remainder, so it keeps its draw.
    """

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_COICOP_DIVISION_COLUMNS,
        division_excess_factors,
    )

    food = UK_LCFS_COICOP_DIVISION_COLUMNS[0]
    # Ten households; every donor drawn mean is 10, so each division expects
    # 100 of drawn spend. Housing's remainder is 120 whatever its levelled
    # parts add to its total.
    means = dict.fromkeys(UK_LCFS_COICOP_DIVISION_COLUMNS, 10.0)
    drawn = dict.fromkeys(UK_LCFS_COICOP_DIVISION_COLUMNS, 120.0)
    drawn[food] = 240.0
    result = division_excess_factors(drawn, means, households=10.0)
    shared = (240.0 + 120.0 * 11) / 1200.0
    assert result["shared_ratio"] == pytest.approx(shared)
    divisions = result["divisions"]
    assert divisions[food]["ratio"] == pytest.approx(2.4)
    assert divisions[food]["factor"] == pytest.approx(shared * 100.0 / 240.0)
    for division in UK_LCFS_COICOP_DIVISION_COLUMNS[1:]:
        assert divisions[division]["ratio"] == pytest.approx(1.2)
        assert divisions[division]["factor"] == 1.0
    # One pass: the levelled food leaves the shared ratio below the others'
    # 1.2, and they keep their draws all the same.
    assert "passes" not in result


def test_recompose_levels_the_divisions_excess_before_the_hold() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_COICOP_DIVISION_COLUMNS,
        recompose_parent_totals,
    )

    housing = "housing_water_and_electricity_consumption"
    food = "food_and_non_alcoholic_beverages_consumption"
    draws = pd.DataFrame(
        {column: [100.0, 100.0] for column in UK_LCFS_COICOP_DIVISION_COLUMNS}
    )
    draws[food] = [300.0, 300.0]
    for column in (
        "electricity_consumption",
        "gas_consumption",
        "liquid_fuel_consumption",
        "solid_fuel_consumption",
        "petrol_spending",
        "diesel_spending",
        "bus_fare_spending",
    ):
        draws[column] = 0.0
    draws["electricity_consumption"] = [20.0, 20.0]
    # The chain's draws of the parts: housing nets 20 of drawn energy.
    drawn = pd.DataFrame(
        {
            "domestic_energy_consumption": [20.0, 20.0],
            "liquid_fuel_consumption": [0.0, 0.0],
            "solid_fuel_consumption": [0.0, 0.0],
            "petrol_spending": [0.0, 0.0],
            "diesel_spending": [0.0, 0.0],
            "bus_fare_spending": [0.0, 0.0],
        }
    )
    # The donor's drawn spend per household: housing's is its total less the
    # parts the stage levels.
    means = dict.fromkeys(UK_LCFS_COICOP_DIVISION_COLUMNS, 100.0)
    means[housing] = 80.0
    out, receipt = recompose_parent_totals(
        draws,
        drawn=drawn,
        parameters=_recompose_declaration(levelled=True),
        weights=np.array([1.0, 1.0]),
        donor_support=_WIDE_RECOMPOSE_SUPPORT,
        donor_division_means=means,
    )
    levelling = receipt["division_levelling"]
    shared = levelling["shared_ratio"]
    # Food alone stands above the shared ratio and comes down to it.
    assert levelling["divisions"][food]["factor"] < 1.0
    assert out[food].tolist() == pytest.approx([shared * 100.0, shared * 100.0])
    # Housing's 80 remainder against the donor's 80 sits below it, and keeps
    # its draw beside its 20 of electricity.
    assert receipt["parents"][housing]["levelling_factor"] == 1.0
    assert out[housing].tolist() == [100.0, 100.0]
    with pytest.raises(ValueError, match="division means"):
        recompose_parent_totals(
            draws,
            drawn=drawn,
            parameters=_recompose_declaration(levelled=True),
            weights=np.array([1.0, 1.0]),
            donor_support=_WIDE_RECOMPOSE_SUPPORT,
        )


def test_recompose_refuses_a_drifted_levelling_declaration() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import check_recomposed_parents

    declared = _recompose_declaration(levelled=True)
    check_recomposed_parents(declared)
    drifted = {
        **declared,
        "level_division_excess": {
            **declared["level_division_excess"],
            "rule": "to_donor_totals",
        },
    }
    with pytest.raises(ValueError, match="not the rule the stage applies"):
        check_recomposed_parents(drifted)


def test_recompose_writes_each_total_around_its_levelled_parts() -> None:
    """Totals keep the chain's own split and hold the levelled parts (#1113)."""

    from microcosm.build.uk_runtime.lcfs_consumption import recompose_parent_totals
    from microcosm.build.uk_runtime.ledger_fact_vendoring import vendored_rows

    # The chain's draws of the parts, before any step re-levelled them.
    drawn = pd.DataFrame(
        {
            "domestic_energy_consumption": [2000.0, 900.0, 0.0],
            "liquid_fuel_consumption": [300.0, 0.0, 0.0],
            "solid_fuel_consumption": [0.0, 50.0, 0.0],
            "petrol_spending": [800.0, 0.0, 0.0],
            "diesel_spending": [0.0, 700.0, 0.0],
            "bus_fare_spending": [100.0, 0.0, 50.0],
        }
    )
    # The levelled parts, beside the totals as the chain drew them; the
    # heating fuels are drawn parts, added back unchanged.
    draws = pd.DataFrame(
        {
            "housing_water_and_electricity_consumption": [7000.0, 600.0, 800.0],
            "electricity_consumption": [900.0, 600.0, 0.0],
            "gas_consumption": [700.0, 0.0, 0.0],
            "liquid_fuel_consumption": [300.0, 0.0, 0.0],
            "solid_fuel_consumption": [0.0, 50.0, 0.0],
            "transport_consumption": [2000.0, 1000.0, 0.0],
            "petrol_spending": [1500.0, 0.0, 0.0],
            "diesel_spending": [0.0, 900.0, 0.0],
            # Priced bus fares: journeys times yield, not the chain's draw.
            "bus_fare_spending": [0.0, 250.0, 400.0],
            "food_and_non_alcoholic_beverages_consumption": [1.0, 2.0, 3.0],
        }
    )
    weights = np.array([2.0, 1.0, 3.0])

    out, receipt = recompose_parent_totals(
        draws,
        drawn=drawn,
        parameters=_recompose_declaration(),
        weights=weights,
        donor_support=_WIDE_RECOMPOSE_SUPPORT,
    )

    # Housing: 7000 - 2300 + 1900; 600 - 950 floors at 0, + 650, so the total
    # holds its solid fuel as well as its electricity; 800 + 0.
    assert out["housing_water_and_electricity_consumption"].tolist() == [
        6600.0,
        650.0,
        800.0,
    ]
    # Transport nets the drawn fuel and bus and adds the levelled fuel and the
    # priced bus: 2000 - 900 + 1500; 1000 - 700 + 1150; 0 - 50 floors at 0, + 400.
    assert out["transport_consumption"].tolist() == [2600.0, 1450.0, 400.0]
    assert out["food_and_non_alcoholic_beverages_consumption"].tolist() == [
        1.0,
        2.0,
        3.0,
    ]
    # Without uprating factors every part is at the parent's factor: no residue.
    for parent in receipt["parents"].values():
        assert parent["uprating_residue"]["weighted_residue_gbp"] == 0.0

    # With the parent on a 1.02 bridge, drawn energy and bus left at 1.0 and
    # petrol at 0.9, the remainders keep the gap between the factors: housing
    # (2 x 2300 + 950) x 0.02; transport 1600 x (1.02 / 0.9 - 1) + 700 x 0.02
    # + 350 x 0.02 (the #1167 re-review's item 2, recorded not corrected).
    _, with_factors = recompose_parent_totals(
        draws,
        drawn=drawn,
        parameters=_recompose_declaration(),
        weights=weights,
        donor_support=_WIDE_RECOMPOSE_SUPPORT,
        uprating_factors={
            "housing_water_and_electricity_consumption": 1.02,
            "transport_consumption": 1.02,
            "petrol_spending": 0.9,
        },
    )
    housing = with_factors["parents"]["housing_water_and_electricity_consumption"]
    transport = with_factors["parents"]["transport_consumption"]
    assert housing["uprating_residue"]["weighted_residue_gbp"] == pytest.approx(111.0)
    assert transport["uprating_residue"]["weighted_residue_gbp"] == pytest.approx(
        1600.0 * (1.02 / 0.9 - 1.0) + 700.0 * 0.02 + 350.0 * 0.02
    )
    assert transport["uprating_residue"]["part_factors"]["petrol_spending"] == 0.9
    housing = receipt["parents"]["housing_water_and_electricity_consumption"]
    assert housing["drawn_subtracts"] == [
        "domestic_energy_consumption",
        "liquid_fuel_consumption",
        "solid_fuel_consumption",
    ]
    assert housing["weighted_drawn_total"] == 2.0 * 7000.0 + 600.0 + 3.0 * 800.0
    assert housing["rows_floored"] == 1
    assert housing["weighted_floored_mass"] == 350.0
    assert housing["weighted_remainder"] == pytest.approx(
        housing["weighted_drawn_total"]
        - housing["weighted_drawn_subtracts"]
        + housing["weighted_floored_mass"]
    )
    assert housing["rows_below_components"] == 0
    assert housing["maximum_total"] == "donor_support"
    assert housing["rows_held_at_maximum"] == 0
    assert housing["weighted_held_mass"] == 0.0
    transport = receipt["parents"]["transport_consumption"]
    assert transport["drawn_subtracts"] == [
        "petrol_spending",
        "diesel_spending",
        "bus_fare_spending",
    ]
    assert transport["weighted_total"] == 2.0 * 2600.0 + 1450.0 + 3.0 * 400.0
    assert transport["weighted_components"] == 2.0 * 1500.0 + 1150.0 + 3.0 * 400.0
    assert transport["rows_floored"] == 1
    published = receipt["published_fuels"]
    expected = [
        float(
            vendored_rows(
                "ons_household_expenditure_facts.json",
                concept=concept,
                period_type="calendar_year",
                period_value=2024,
                geography_id="K02000001",
                dimensions={"coicop": coicop, "frequency": "annual"},
            )[0]["value"]
        )
        for coicop, concept in (
            ("04.5.3", "ons.household_expenditure.liquid_fuels"),
            ("04.5.4", "ons.household_expenditure.solid_fuels"),
        )
    ]
    assert [entry["value"] for entry in published["classes"]] == expected
    assert [entry["column"] for entry in published["classes"]] == [
        "liquid_fuel_consumption",
        "solid_fuel_consumption",
    ]
    assert published["total"] == pytest.approx(sum(expected))


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (
            lambda d: d["parents"]["transport_consumption"].update(
                drawn_subtracts=["petrol_spending"]
            ),
            "not its draw less",
        ),
        (
            lambda d: d["parents"]["housing_water_and_electricity_consumption"].update(
                components=["electricity_consumption"]
            ),
            "not its draw less",
        ),
        (lambda d: d["parents"].pop("transport_consumption"), "must declare"),
        (
            lambda d: d["published_fuels"].update(resource="family_resources.json"),
            "not a vendored",
        ),
        (
            lambda d: d["published_fuels"]["classes"][0].update(concept="ons.other"),
            "expected one",
        ),
        (
            lambda d: d["published_fuels"]["classes"][0].update(column="gas"),
            "not a heating-fuel column",
        ),
        (
            lambda d: d["published_fuels"]["classes"].pop(),
            "once each",
        ),
        (lambda d: d.pop("maximum_total"), "maximum_total"),
    ],
)
def test_recompose_refuses_a_declaration_it_does_not_apply(change, match) -> None:
    import copy

    from microcosm.build.uk_runtime.lcfs_consumption import recompose_parent_totals

    declared = copy.deepcopy(_recompose_declaration())
    change(declared)
    columns = (
        "housing_water_and_electricity_consumption",
        "domestic_energy_consumption",
        "electricity_consumption",
        "gas_consumption",
        "liquid_fuel_consumption",
        "solid_fuel_consumption",
        "transport_consumption",
        "petrol_spending",
        "diesel_spending",
        "bus_fare_spending",
    )
    draws = pd.DataFrame({column: [1.0] for column in columns})
    with pytest.raises(ValueError, match=match):
        recompose_parent_totals(
            draws,
            drawn=draws,
            parameters=declared,
            weights=[1.0],
            donor_support=_WIDE_RECOMPOSE_SUPPORT,
        )


def test_recompose_holds_each_total_to_the_donor_maximum() -> None:
    """A total is held to the donor's maximum of it, never below its parts (#1164)."""

    from microcosm.build.uk_runtime.lcfs_consumption import recompose_parent_totals

    drawn = pd.DataFrame(
        {
            "domestic_energy_consumption": [2000.0, 100.0, 0.0],
            "liquid_fuel_consumption": [0.0, 0.0, 0.0],
            "solid_fuel_consumption": [0.0, 0.0, 0.0],
            "petrol_spending": [0.0, 0.0, 0.0],
            "diesel_spending": [0.0, 0.0, 0.0],
            "bus_fare_spending": [0.0, 0.0, 0.0],
        }
    )
    draws = pd.DataFrame(
        {
            # Remainders 5800, 4900 and 3000 before the levelled energy.
            "housing_water_and_electricity_consumption": [7800.0, 5000.0, 3000.0],
            "electricity_consumption": [2500.0, 700.0, 4000.0],
            "gas_consumption": [1500.0, 200.0, 3000.0],
            "liquid_fuel_consumption": [0.0, 0.0, 0.0],
            "solid_fuel_consumption": [0.0, 0.0, 0.0],
            "transport_consumption": [10.0, 10.0, 10.0],
            "petrol_spending": [0.0, 0.0, 0.0],
            "diesel_spending": [0.0, 0.0, 0.0],
            "bus_fare_spending": [0.0, 0.0, 0.0],
        }
    )
    support = {**_WIDE_RECOMPOSE_SUPPORT}
    support["housing_water_and_electricity_consumption"] = (0.0, 6500.0)

    out, receipt = recompose_parent_totals(
        draws,
        drawn=drawn,
        parameters=_recompose_declaration(),
        weights=np.array([2.0, 1.0, 3.0]),
        donor_support=support,
    )

    # 5800 + 4000 is held at 6500; 4900 + 900 is within it; 3000 + 7000 would
    # be held at 6500, below its parts, so it keeps the parts alone.
    assert out["housing_water_and_electricity_consumption"].tolist() == [
        6500.0,
        5800.0,
        7000.0,
    ]
    housing = receipt["parents"]["housing_water_and_electricity_consumption"]
    assert housing["rows_held_at_maximum"] == 2
    assert housing["weighted_held_mass"] == 2.0 * 3300.0 + 3.0 * 3000.0
    assert housing["rows_below_components"] == 0
    assert housing["weighted_total"] == pytest.approx(
        housing["weighted_remainder"]
        + housing["weighted_components"]
        - housing["weighted_held_mass"]
    )
    with pytest.raises(ValueError, match="no donor support"):
        recompose_parent_totals(
            draws,
            drawn=drawn,
            parameters=_recompose_declaration(),
            weights=np.array([2.0, 1.0, 3.0]),
            donor_support={"transport_consumption": (0.0, 1e9)},
        )


def test_recompose_is_a_no_op_when_undeclared() -> None:
    import dataclasses

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        lcfs_recompose_from_remainder,
    )

    committed = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    stage = dataclasses.replace(
        committed,
        operations=tuple(
            operation
            for operation in committed.operations
            if operation.kind != "recompose_from_remainder"
        ),
    )
    draws = pd.DataFrame({"transport_consumption": [1.0]})

    out, receipt = lcfs_recompose_from_remainder(
        stage, draws, drawn=draws, weights=[1.0], donor_support={}
    )

    assert out is draws and receipt is None


def test_recipient_counts_adults_and_children_by_age_not_engine_flags() -> None:
    """The LCFS G018/G019 split is age 18, which the recipient counts from age.

    The engine's is_adult and is_child flags are deprecated (policyengine-uk
    #1896), so the household counts never ask the engine for them
    (uk-data#486, microcosm#1095).
    """

    from types import SimpleNamespace

    person = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4, 5],
            "person_benunit_id": [1, 1, 1, 2, 2],
            "person_household_id": [1, 1, 1, 2, 2],
            "age": [40.0, 10.0, 70.0, 17.0, 18.0],
        }
    )
    household = pd.DataFrame(
        {
            "household_id": [1, 2],
            "num_vehicles": [1, 0],
            "household_gross_income": [3e4, 2e4],
            "household_weight": [1.0, 1.0],
        }
    )
    frame = uk_national_frame(
        person=person,
        benunit=pd.DataFrame({"benunit_id": [1, 2]}),
        household=household,
        time_period="2024",
    )
    requested: list[str] = []

    class _Engine:
        def variable_metadata(self, name):
            return SimpleNamespace(entity="household")

        def materialize(self, frame, variables, period):
            requested.extend(variables)
            return {name: np.zeros(2) for name in variables}

    result = recipient_predictors(frame, _Engine())
    assert result["household_adult_count"].tolist() == [2.0, 1.0]
    assert result["household_child_count"].tolist() == [1.0, 1.0]
    assert not {"is_adult", "is_child"} & set(requested)


#: The prepayment meter's declared codes (microcosm#1110).
_PREPAYMENT_CODES = ("b1751", "b1701", "b233", "c45114", "c45214")

#: The licence step's donor exclusion, as the stage declares it: the
#: households whose licence is free by rule (microcosm#2040).
_LICENCE_EXCLUSION = {
    "rule": "oldest_person_age_and_person_code_positive",
    "minimum_oldest_person_age": 75,
    "person_codes": ["p038"],
}


def test_flag_donor_rule_reads_any_positive_code() -> None:
    # microcosm#1110: b1751, b1701 and b233 are what the household last put on an
    # electricity, gas or combined key/meter, c45114/c45214 the diary's
    # slot-meter lines; an account payment (b489) is not prepayment. The
    # licence's one code is the licence fee paid, b181 (microcosm#2040).
    from microcosm.build.uk_runtime.lcfs_consumption import lcfs_flag_from_codes

    household = pd.DataFrame(
        _energy_codes(
            6,
            b1751=[9.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            b1701=[0.0, 4.0, 0.0, 0.0, 0.0, 0.0],
            b233=[0.0, 0.0, 12.0, 0.0, 0.0, 0.0],
            c45114=[0.0, 0.0, 0.0, 3.0, 0.0, 0.0],
            c45214=[0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
        )
    ).assign(
        b489=[0.0, 0.0, 0.0, 0.0, 20.0, 0.0],
        b181=[3.3, 0.0, 0.0, 3.3, 0.0, -1.0],
    )
    assert lcfs_flag_from_codes(household, _PREPAYMENT_CODES).tolist() == [
        1.0,
        1.0,
        1.0,
        1.0,
        0.0,
        0.0,
    ]
    assert lcfs_flag_from_codes(household, ("b181",)).tolist() == [
        1.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
    ]
    with pytest.raises(ValueError, match="b233"):
        lcfs_flag_from_codes(household.drop(columns="b233"), _PREPAYMENT_CODES)


def test_oldest_member_age_and_its_band() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import (
        frame_oldest_person_age,
        lcfs_oldest_person_age,
        oldest_person_age_band,
    )

    household = pd.DataFrame({"case": [3, 1, 2]})
    person = pd.DataFrame(
        {"case": [1, 1, 2, 3, 3, 3], "a005p": [34, 71, 29, 8, 80, 45]}
    )
    assert lcfs_oldest_person_age(person, household).tolist() == [80.0, 71.0, 29.0]
    with pytest.raises(ValueError, match="a005p"):
        lcfs_oldest_person_age(person[person["case"] != 2], household)

    frame = uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": [1, 2, 3, 4],
                "person_benunit_id": [2, 1, 3, 1],
                "person_household_id": [2, 1, 3, 1],
                "age": [19.0, 40.0, 64.0, 76.0],
            }
        ),
        benunit=pd.DataFrame({"benunit_id": [1, 2, 3]}),
        household=pd.DataFrame(
            {"household_id": [1, 2, 3], "household_weight": [1.0, 1.0, 1.0]}
        ),
        time_period="2024",
    )
    assert frame_oldest_person_age(frame).tolist() == [76.0, 19.0, 64.0]

    # A band counts the declared edges the age reaches: under 30 is band 0,
    # 75 and over band 4.
    assert oldest_person_age_band(
        [29, 30, 44.5, 45, 74, 75, 90], (30, 45, 65, 75)
    ).tolist() == [0.0, 1.0, 1.0, 2.0, 3.0, 4.0, 4.0]


def _prepayment_donor_and_recipient() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    n = 400
    tenure = rng.choice(["RENT_FROM_COUNCIL", "RENT_PRIVATELY", "OWNED_OUTRIGHT"], n)
    donor = pd.DataFrame(
        {
            "household_adult_count": rng.integers(1, 4, n),
            "household_child_count": rng.integers(0, 3, n),
            "region": rng.choice(["LONDON", "WALES", "NORTHERN_IRELAND"], n),
            "employment_income": rng.uniform(0, 6e4, n),
            "self_employment_income": rng.uniform(0, 1e4, n),
            "private_pension_income": rng.uniform(0, 2e4, n),
            "hbai_household_net_income": rng.uniform(5e3, 8e4, n),
            "tenure_type": tenure,
            "accommodation_type": rng.choice(["FLAT", "HOUSE_TERRACED"], n),
            "num_vehicles": rng.integers(0, 3, n),
            "household_weight": rng.uniform(500, 1500, n),
        }
    )
    # Renters prepay more often, so the flag depends on the predictors.
    renter = tenure != "OWNED_OUTRIGHT"
    donor["uses_energy_prepayment_meter"] = (
        rng.random(n) < np.where(renter, 0.4, 0.05)
    ).astype(float)
    recipient = donor.drop(
        columns=["household_weight", "uses_energy_prepayment_meter"]
    ).iloc[:120]
    return donor, recipient.reset_index(drop=True)


def _prepayment_parameters(**changes) -> dict:
    return {
        "kind": "impute_lcfs_flag",
        "output": "uses_energy_prepayment_meter",
        "codes": list(_PREPAYMENT_CODES),
        "rule": "any_code_positive",
        "seed": 0,
        "salt": "lcfs_prepayment_meter",
        "n_estimators": 8,
        **changes,
    }


def _licence_parameters(**changes) -> dict:
    return {
        "kind": "impute_lcfs_flag",
        "output": "pays_tv_licence_fee",
        "codes": ["b181"],
        "rule": "any_code_positive",
        "extra_predictors": {"oldest_person_age_band": [30, 45, 65, 75]},
        "exclude_donors": dict(_LICENCE_EXCLUSION),
        "seed": 0,
        "n_estimators": 8,
        "probability_output": "tv_licence_holding_probability",
        **changes,
    }


def test_prepayment_meter_draw_is_keyed_on_the_household() -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import impute_lcfs_flag

    donor, recipient = _prepayment_donor_and_recipient()
    ids = np.arange(1001, 1001 + len(recipient))
    weights = np.full(len(recipient), 250.0)

    first = impute_lcfs_flag(
        _prepayment_parameters(),
        donor=donor,
        recipient=recipient,
        household_ids=ids,
        weights=weights,
    )
    order = np.random.default_rng(3).permutation(len(recipient))
    permuted = impute_lcfs_flag(
        _prepayment_parameters(),
        donor=donor,
        recipient=recipient.iloc[order].reset_index(drop=True),
        household_ids=ids[order],
        weights=weights[order],
    )

    # Without a probability output the step stores its own draw.
    assert set(first.columns) == {"uses_energy_prepayment_meter"}
    flags = first.columns["uses_energy_prepayment_meter"]
    assert flags.dtype == bool
    assert 0 < flags.sum() < len(recipient)
    assert (permuted.columns["uses_energy_prepayment_meter"] == flags[order]).all()
    receipt = first.receipt
    assert receipt["operation"] == "impute_lcfs_flag"
    assert receipt["rule"] == "any_code_positive"
    assert "extra_predictors" not in receipt and "excluded_donors" not in receipt
    assert receipt["salt"] == "lcfs_prepayment_meter"
    assert receipt["donor_share"] == pytest.approx(
        np.average(
            donor["uses_energy_prepayment_meter"], weights=donor["household_weight"]
        )
    )
    assert receipt["recipient_share"] == pytest.approx(flags.mean())
    gb = recipient["region"].to_numpy() != "NORTHERN_IRELAND"
    assert receipt["recipient_share_great_britain"] == pytest.approx(flags[gb].mean())
    assert receipt["recipient_households_great_britain"] == pytest.approx(
        250.0 * flags[gb].sum()
    )
    assert first.fit_weight_records[0].fit_name.endswith(
        ":uses_energy_prepayment_meter"
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"output": ""}, "declared output"),
        ({"codes": []}, "distinct LCF codes"),
        ({"codes": ["b181", "b181"]}, "distinct LCF codes"),
        ({"rule": "b489_or_b490_nonzero"}, "unsupported"),
        ({"salt": ""}, "declared salt"),
        ({"seed": "0"}, "integer seed"),
        ({"n_estimators": True}, "integer seed"),
        ({"extra_predictors": {"age": [30]}}, "extra predictor"),
        ({"extra_predictors": {"oldest_person_age_band": [45, 30]}}, "rising"),
        ({"extra_predictors": {"oldest_person_age_band": []}}, "rising"),
        ({"exclude_donors": "p038"}, "exclude_donors must be a mapping"),
        (
            {"exclude_donors": {**_LICENCE_EXCLUSION, "rule": "oldest_75"}},
            "unsupported impute_lcfs_flag donor exclusion rule",
        ),
        (
            {"exclude_donors": {**_LICENCE_EXCLUSION, "minimum_oldest_person_age": 0}},
            "positive minimum_oldest_person_age",
        ),
        (
            {
                "exclude_donors": {
                    **_LICENCE_EXCLUSION,
                    "minimum_oldest_person_age": True,
                }
            },
            "positive minimum_oldest_person_age",
        ),
        (
            {"exclude_donors": {**_LICENCE_EXCLUSION, "person_codes": []}},
            "distinct LCF person codes",
        ),
        ({"probability_output": ""}, "declared probability_output"),
        # A step that stores its gate's probability draws nothing, so a salt
        # there would declare a stream no draw reads.
        ({"probability_output": "p"}, "declares no salt"),
    ],
)
def test_flag_step_refuses_a_malformed_declaration(changes, message) -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import lcfs_flag_step

    with pytest.raises(ValueError, match=message):
        lcfs_flag_step(_prepayment_parameters(**changes))
    # A drawing step needs its salt; a probability step needs none.
    with pytest.raises(ValueError, match="declared salt"):
        lcfs_flag_step(_licence_parameters(probability_output=None))
    assert lcfs_flag_step(_licence_parameters()).salt is None


def test_flag_steps_write_the_stage_outputs_each_once() -> None:
    """The committed stage declares the prepayment meter and the licence; two
    steps never share an output or a salt, and a step whose column is not the
    stage's output is refused (microcosm#2040)."""

    import dataclasses

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.source_manifest import SourceOperationSpec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        LCFSFlagExclusion,
        lcfs_flag_operations,
        lcfs_flag_step,
        lcfs_flags,
    )

    committed = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    steps = lcfs_flag_operations(committed)
    assert [step.output for step in steps] == [
        "uses_energy_prepayment_meter",
        "pays_tv_licence_fee",
    ]
    assert not steps[0].extra_predictors
    assert steps[0].exclude_donors is None and steps[0].probability_output is None
    assert steps[0].salt == "lcfs_prepayment_meter"
    assert dict(steps[1].extra_predictors) == {
        "oldest_person_age_band": (30, 45, 65, 75)
    }
    # The licence step stores its gate's probability, which tv_licence_holding
    # draws from on its own salt, and fits without the free licences.
    assert steps[1].probability_output == "tv_licence_holding_probability"
    assert steps[1].salt is None
    assert steps[1].exclude_donors == LCFSFlagExclusion(
        rule="oldest_person_age_and_person_code_positive",
        minimum_oldest_person_age=75.0,
        person_codes=("p038",),
    )
    for changes, repeated in (
        ({"output": "pays_other"}, "salt"),
        ({"salt": "lcfs_other"}, "output"),
    ):
        parameters = {
            key: value
            for key, value in _prepayment_parameters(**changes).items()
            if key != "kind"
        }
        twin = dataclasses.replace(
            committed,
            operations=(
                *committed.operations,
                SourceOperationSpec(kind="impute_lcfs_flag", parameters=parameters),
            ),
        )
        with pytest.raises(ValueError, match=f"repeat a {repeated}"):
            lcfs_flag_operations(twin)

    donor, recipient = _prepayment_donor_and_recipient()
    donor["prepays"] = donor["uses_energy_prepayment_meter"]
    with pytest.raises(ValueError, match="not the stage's output columns"):
        lcfs_flags(
            (lcfs_flag_step(_prepayment_parameters(output="prepays")),),
            donor=donor,
            recipient=recipient,
            household_ids=np.arange(len(recipient)),
            weights=np.ones(len(recipient)),
        )


def _licence_donor_and_recipient() -> tuple[pd.DataFrame, pd.DataFrame]:
    donor, recipient = _prepayment_donor_and_recipient()
    rows = np.arange(len(donor))
    donor["oldest_person_age"] = 20.0 + (rows * 7) % 75
    # One diary in five records no licence payment, and one in two of the
    # oldest households, whose free licences the diary does not see: the
    # households the fit leaves out.
    free = (donor["oldest_person_age"] >= 75) & (rows % 2 == 0)
    donor["pays_tv_licence_fee"] = np.where((rows % 5 == 0) | free, 0.0, 1.0)
    donor["pays_tv_licence_fee_fit_excluded"] = free.to_numpy()
    recipient = recipient.assign(
        oldest_person_age=donor["oldest_person_age"].iloc[: len(recipient)].to_numpy()
    )
    return donor, recipient


def test_licence_flag_stores_the_gate_probability_fitted_without_free_licences() -> (
    None
):
    """The licence step draws nothing: it stores each household's gate
    probability of paying, which follows the household in any row order, and
    its fit leaves out the donors whose licence is free by rule, so the oldest
    households' chance of paying is not pulled down by licences nobody pays
    for (María's ruling of 2026-12-15, microcosm#2040)."""

    from microcosm.build.uk_runtime.lcfs_consumption import impute_lcfs_flag
    from microcosm.build.uk_runtime.receipt_counts import rounded_count

    donor, recipient = _licence_donor_and_recipient()
    ids = np.arange(2001, 2001 + len(recipient))
    weights = np.linspace(200.0, 300.0, len(recipient))

    def fit(order, **changes):
        return impute_lcfs_flag(
            _licence_parameters(**changes),
            donor=donor,
            recipient=recipient.iloc[order].reset_index(drop=True),
            household_ids=ids[order],
            weights=weights[order],
        )

    rows = np.arange(len(recipient))
    first = fit(rows)
    order = np.random.default_rng(5).permutation(len(recipient))
    permuted = fit(order)

    assert set(first.columns) == {"tv_licence_holding_probability"}
    probability = first.columns["tv_licence_holding_probability"]
    assert probability.dtype == float
    assert ((probability >= 0.0) & (probability <= 1.0)).all()
    assert permuted.columns["tv_licence_holding_probability"] == pytest.approx(
        probability[order]
    )

    receipt = first.receipt
    assert receipt["output"] == "pays_tv_licence_fee"
    assert receipt["codes"] == ["b181"]
    assert "salt" not in receipt and "recipient_share" not in receipt
    assert receipt["probability_output"] == "tv_licence_holding_probability"
    assert receipt["recipient_probability_share"] == pytest.approx(
        np.average(probability, weights=weights)
    )
    assert receipt["extra_predictors"] == {"oldest_person_age_band": [30, 45, 65, 75]}
    kept = ~donor["pays_tv_licence_fee_fit_excluded"].to_numpy()
    assert receipt["donor_share"] == pytest.approx(
        np.average(
            donor["pays_tv_licence_fee"][kept], weights=donor["household_weight"][kept]
        )
    )
    left_out = int((~kept).sum())
    assert receipt["excluded_donors"] == {
        "rule": "oldest_person_age_and_person_code_positive",
        "minimum_oldest_person_age": 75.0,
        "person_codes": ["p038"],
        "households": rounded_count(left_out),
        "weighted_share": pytest.approx(
            donor["household_weight"][~kept].sum() / donor["household_weight"].sum()
        ),
    }
    assert first.fit_weight_records[0].fit_name.endswith(":pays_tv_licence_fee")

    # With the free licences in the fit, the oldest households pay less often.
    kept_all = fit(rows, exclude_donors=None)
    oldest = recipient["oldest_person_age"].to_numpy() >= 75
    assert (
        probability[oldest].mean()
        > kept_all.columns["tv_licence_holding_probability"][oldest].mean()
    )
    assert "excluded_donors" not in kept_all.receipt

    donor["pays_tv_licence_fee_fit_excluded"] = True
    with pytest.raises(ValueError, match="leaves every donor out"):
        fit(rows)


def test_licence_fit_leaves_out_the_free_licence_donors() -> None:
    """A donor is left out where its oldest member is 75 or over and any
    member has Pension Credit (p038 positive), as the uk-bbc-levy model reads
    the free licences; the donor table carries the mark only where a step
    declares the exclusion (microcosm#2040)."""

    from microcosm.build.uk_runtime.lcfs_consumption import (
        LCFSFlagExclusion,
        lcfs_flag_excluded_donors,
        lcfs_flag_step,
    )

    exclusion = LCFSFlagExclusion(
        rule="oldest_person_age_and_person_code_positive",
        minimum_oldest_person_age=75.0,
        person_codes=("p038",),
    )
    household = pd.DataFrame({"case": [5, 1, 2, 3, 4]})
    person = pd.DataFrame(
        {
            "case": [1, 1, 2, 3, 3, 4, 5],
            "a005p": [80, 60, 74, 75, 70, 90, 76],
            # Pension Credit on the younger member of 1, on 2 at 74, on 3 at
            # exactly 75, on none of 4, and blank on 5.
            "p038": [0.0, 30.0, 25.0, 12.0, 0.0, 0.0, " "],
        }
    )
    assert lcfs_flag_excluded_donors(person, household, exclusion).tolist() == [
        False,
        True,
        False,
        True,
        False,
    ]
    with pytest.raises(ValueError, match="p038"):
        lcfs_flag_excluded_donors(person.drop(columns="p038"), household, exclusion)

    lcfs_person, lcfs_household = _synthetic_lcfs_donor()
    steps = (
        lcfs_flag_step(_prepayment_parameters()),
        lcfs_flag_step(_licence_parameters()),
    )
    donor = clean_lcfs_consumption_table(lcfs_person, lcfs_household, flags=steps)
    marked = donor["pays_tv_licence_fee_fit_excluded"].to_numpy()
    assert marked.dtype == bool
    assert (
        marked.tolist()
        == lcfs_flag_excluded_donors(lcfs_person, lcfs_household, exclusion).tolist()
    )
    assert 0 < marked.sum() < len(marked)
    plain = clean_lcfs_consumption_table(lcfs_person, lcfs_household, flags=steps[:1])
    assert "pays_tv_licence_fee_fit_excluded" not in plain
    assert "oldest_person_age" not in plain


def test_prepayment_meter_is_exported_for_the_engines_that_read_it() -> None:
    # policyengine-uk reads uses_energy_prepayment_meter from 2.123.3 for the
    # Energy Price Guarantee prepayment discount; an older engine ignores a
    # column it does not know, so the release carries it now (microcosm#1110).
    from microcosm.build.uk_runtime.national_frame import (
        UK_RELEASE_EXPORT_DROPPED_COLUMNS,
        uk_release_export_frame,
    )

    assert (
        "uses_energy_prepayment_meter"
        not in UK_RELEASE_EXPORT_DROPPED_COLUMNS["household"]
    )
    frame = uk_national_frame(
        person=pd.DataFrame(
            {"person_id": [1], "person_benunit_id": [1], "person_household_id": [10]}
        ),
        benunit=pd.DataFrame({"benunit_id": [1]}),
        household=pd.DataFrame(
            {
                "household_id": [10],
                "household_weight": [1.0],
                "uses_energy_prepayment_meter": [True],
            }
        ),
        time_period="2024",
    )
    exported = uk_release_export_frame(frame)
    assert exported.table("household")["uses_energy_prepayment_meter"].tolist() == [
        True
    ]


def test_gas_payer_draws_rank_likely_payers_and_draw_positive_gas() -> None:
    """The connection walk's inputs come from two donor gas fits (#1164).

    The classifier's probability of paying for gas follows the donor (here,
    houses pay and flats mostly do not), and the amount model draws a positive
    gas spend for every recipient; a donor without zero-gas households has
    nobody to learn non-payers from and is refused.
    """

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import (
        gas_payer_draws,
        lcfs_energy_pricing,
    )

    energy = lcfs_energy_pricing(
        load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    )
    assert energy is not None and energy.connect_rule == "gas_payer_probability_order"
    rng = np.random.default_rng(4)
    n = 400

    def table(rows: int) -> pd.DataFrame:
        flat = np.arange(rows) % 2 == 0
        return pd.DataFrame(
            {
                "household_adult_count": np.full(rows, 2.0),
                "household_child_count": np.zeros(rows),
                "region": np.full(rows, "LONDON", dtype=object),
                "employment_income": rng.uniform(1e4, 6e4, rows),
                "self_employment_income": np.zeros(rows),
                "private_pension_income": np.zeros(rows),
                "hbai_household_net_income": rng.uniform(1e4, 6e4, rows),
                "tenure_type": np.full(rows, "OWNED_OUTRIGHT", dtype=object),
                "accommodation_type": np.where(flat, "FLAT", "HOUSE_DETACHED"),
                "num_vehicles": np.ones(rows),
            }
        )

    donor = table(n)
    flats = donor["accommodation_type"].eq("FLAT").to_numpy()
    donor["household_weight"] = 1000.0
    donor["gas_consumption"] = np.where(
        flats & (np.arange(n) % 8 != 0), 0.0, rng.uniform(400.0, 1500.0, n)
    )
    for column in UK_LCFS_CONSUMPTION_TARGET_COLUMNS:
        if column not in donor:
            donor[column] = 0.0
    recipient = table(60)
    draws = gas_payer_draws(
        donor=donor,
        recipient=recipient,
        household_ids=np.arange(60) + 1,
        energy=energy,
    )

    recipient_flats = recipient["accommodation_type"].eq("FLAT").to_numpy()
    assert draws.probability.shape == (60,)
    assert (
        draws.probability[~recipient_flats].mean()
        > draws.probability[recipient_flats].mean() + 0.3
    )
    assert (draws.positive_spend > 0).all()
    assert draws.receipt["amount_regime"] == "positive_only"
    assert draws.receipt["salt"] == "lcfs_gas_connection"
    assert 0.0 < draws.receipt["donor_gas_payer_share"] < 1.0
    assert [
        record.fit_name.rsplit(":", 1)[1] for record in draws.fit_weight_records
    ] == [
        "gas_payer",
        "gas_payer_amount",
    ]
    assert draws.fit_weight_records[0].weight_kind == "explicit"
    everyone = donor.assign(gas_consumption=rng.uniform(400.0, 1500.0, n))
    with pytest.raises(ValueError, match="no zero-gas or no gas-paying"):
        gas_payer_draws(
            donor=everyone,
            recipient=recipient,
            household_ids=np.arange(60) + 1,
            energy=energy,
        )


def test_lcfs_draws_move_only_for_the_households_whose_inputs_move() -> None:
    """Keyed on household ids: reordering, one changed and one added move no other."""

    from test_support.microcosm_build.uk_keyed_draws import (
        assert_draws_are_keyed_on_ids,
    )

    donor = clean_lcfs_consumption_table(*_synthetic_lcfs_donor())
    recipient = donor.iloc[:10].loc[:, list(UK_LCFS_CONSUMPTION_PREDICTORS)]

    def draw(rows: pd.DataFrame, ids: np.ndarray) -> pd.DataFrame:
        return impute_lcfs_consumption(
            donor, rows, seed=0, n_estimators=5, record_ids=ids
        ).draws.reset_index(drop=True)

    assert_draws_are_keyed_on_ids(
        draw,
        recipient,
        np.arange(1, len(recipient) + 1),
        perturbed_column="hbai_household_net_income",
        perturbed_value=777.0,
    )


def test_excise_share_draws_move_only_for_the_households_whose_inputs_move() -> None:
    """The shares are keyed on household ids too (microcosm#1359)."""

    from microcosm.build.uk_runtime.lcfs_consumption import UK_LCFS_EXCISE_SHARES
    from test_support.microcosm_build.uk_keyed_draws import (
        assert_draws_are_keyed_on_ids,
    )

    donor = clean_lcfs_consumption_table(
        *_synthetic_lcfs_donor(), shares=UK_LCFS_EXCISE_SHARES
    )
    recipient = donor.iloc[:10].loc[:, list(UK_LCFS_CONSUMPTION_PREDICTORS)]

    def draw(rows: pd.DataFrame, ids: np.ndarray) -> pd.DataFrame:
        return impute_lcfs_consumption(
            donor,
            rows,
            seed=0,
            n_estimators=5,
            record_ids=ids,
            targets=(*UK_LCFS_CONSUMPTION_TARGET_COLUMNS, *UK_LCFS_EXCISE_SHARES),
        ).draws.reset_index(drop=True)

    assert_draws_are_keyed_on_ids(
        draw,
        recipient,
        np.arange(1, len(recipient) + 1),
        perturbed_column="hbai_household_net_income",
        perturbed_value=777.0,
    )


def _excise_draws() -> tuple[pd.DataFrame, np.ndarray]:
    """Drawn totals and excise shares of four households (microcosm#1359).

    Tobacco spending is 250, 500, 0 and 0; off-trade alcohol 750, 0, 0 and
    800; on-trade alcohol 200, 0, 300 and 0; gambling stakes 60, 0, 0 and
    100, of which the National Lottery's are 30, 0, 0 and 0 and the betting
    and gaming stakes 0, 0, 0 and 75 (the first household's other 30 are
    society lotteries).
    """

    draws = pd.DataFrame(
        {
            "alcohol_and_tobacco_consumption": [1000.0, 500.0, 0.0, 800.0],
            "restaurants_and_hotels_consumption": [2000.0, 0.0, 600.0, 400.0],
            "recreation_consumption": [3000.0, 1000.0, 0.0, 2000.0],
            TOBACCO_SHARE: [0.25, 1.0, 0.0, 0.0],
            ON_TRADE_SHARE: [0.1, 0.0, 0.5, 0.0],
            GAMBLING_SHARE: [0.02, 0.0, 0.0, 0.05],
            LOTTERY_SHARE: [0.5, 0.0, 0.0, 0.0],
            BETTING_SHARE: [0.0, 0.0, 0.0, 0.75],
        }
    )
    return draws, np.array([1.0e3, 2.0e3, 3.0e3, 4.0e3])


def test_excise_levels_turn_published_rows_into_engine_units(monkeypatch) -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import excise_levels
    from test_support.microcosm_build.uk_excise_facts import (
        excise_declaration,
        patch_excise_facts,
    )

    patch_excise_facts(monkeypatch)
    resolved = excise_levels(excise_declaration())
    levels, volume = resolved.quantities, resolved.volume

    # Litres of pure alcohol over the strength are litres of the product;
    # sticks are cigarettes and kilograms a thousand grams each.
    assert levels["beer_litres"].annual == pytest.approx(2.0e5 / 0.04)
    assert levels["spirits_litres"].annual == pytest.approx(0.5e5 / 0.40)
    assert levels["cigarettes_per_week"].annual == pytest.approx(100.0e6)
    assert levels["hand_rolling_tobacco_grams_per_week"].annual == pytest.approx(0.5e6)
    assert levels["beer_litres"].receipt["source_record_id"] == (
        "synthetic.alcohol_clearances.beer_and_cider.fy2024"
    )
    assert volume.rule == "spending" and volume.on_trade_share is None
    # Two inputs may split one row between them, if they take all of it.
    split = excise_declaration()
    beer = split["outputs"]["beer_litres"]
    split["outputs"]["cider_litres"] = {
        **beer,
        "share": 0.2,
        "strength": {
            "value": 0.045,
            "parameter_path": "household.consumption.alcohol.cider_abv",
        },
    }
    beer["share"] = 0.8
    levels = excise_levels(split).quantities
    assert levels["beer_litres"].annual == pytest.approx(0.8 * 2.0e5 / 0.04)
    assert levels["cider_litres"].annual == pytest.approx(0.2 * 2.0e5 / 0.045)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda d: d.update(resource="other.json"), "must read"),
        (lambda d: d.update(period_type="calendar_year"), "fiscal-year"),
        (lambda d: d.update(weeks_per_year=52.18), "weeks_per_year"),
        (lambda d: d.update(fiscal_start=None), "fiscal_start"),
        (
            lambda d: d["outputs"].update(vape_litres=d["outputs"]["beer_litres"]),
            "cannot write",
        ),
        (
            lambda d: d["outputs"]["cigarettes_per_week"].update(unit="kilogram"),
            "declared in",
        ),
        # A row stored in another unit than the declared one is refused: read
        # as litres of the product, litres of pure alcohol would skip the
        # strength.
        (
            lambda d: (
                d["outputs"]["wine_litres"].update(unit="litre"),
                d["outputs"]["wine_litres"].pop("strength"),
            ),
            "is stored in",
        ),
        (lambda d: d["outputs"]["wine_litres"].pop("strength"), "needs a strength"),
        (
            lambda d: d["outputs"]["cigarettes_per_week"].update(
                strength={"value": 1.0, "parameter_path": "x"}
            ),
            "needs a strength",
        ),
        (
            lambda d: d["outputs"]["wine_litres"]["strength"].pop("parameter_path"),
            "engine parameter",
        ),
        (
            lambda d: d["outputs"]["wine_litres"]["strength"].update(value=12.0),
            r"outside \(0, 1\]",
        ),
        (lambda d: d["outputs"]["beer_litres"].update(share=0.5), "not all of each"),
        (
            lambda d: d["outputs"]["beer_litres"]["dimensions"].update(product="lager"),
            "expected one",
        ),
        (lambda d: d.update(alcohol_volume_weights={"rule": "price"}), "unsupported"),
    ],
)
def test_excise_levels_refuse_a_declaration_they_cannot_apply(
    monkeypatch, change, match
) -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import excise_levels
    from test_support.microcosm_build.uk_excise_facts import (
        excise_declaration,
        patch_excise_facts,
    )

    patch_excise_facts(monkeypatch)
    declaration = excise_declaration()
    change(declaration)

    with pytest.raises(ValueError, match=match):
        excise_levels(declaration)


def test_level_excise_quantities_gives_each_household_its_part(monkeypatch) -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import (
        excise_levels,
        level_excise_quantities,
    )
    from test_support.microcosm_build.uk_excise_facts import (
        excise_declaration,
        patch_excise_facts,
    )

    patch_excise_facts(monkeypatch)
    resolved = excise_levels(excise_declaration())
    levels = resolved.quantities
    draws, weights = _excise_draws()

    quantities, receipt = level_excise_quantities(
        draws, levels=resolved, weights=weights
    )

    alcohol = np.array([950.0, 0.0, 300.0, 800.0])
    tobacco = np.array([250.0, 500.0, 0.0, 0.0])
    np.testing.assert_allclose(
        quantities["beer_litres"],
        levels["beer_litres"].annual * alcohol / (weights @ alcohol),
    )
    # The weekly inputs are the annual quantity over the engine's 52 weeks.
    np.testing.assert_allclose(
        quantities["cigarettes_per_week"] * 52,
        levels["cigarettes_per_week"].annual * tobacco / (weights @ tobacco),
    )
    for column, level in levels.items():
        entry = receipt["outputs"][column]
        assert entry["frame_annual_total"] == pytest.approx(level.annual)
        assert entry["factor"] * entry["key_total"] == pytest.approx(level.annual)
        assert (
            entry["positive_share"] == receipt["keys"][entry["key"]]["positive_share"]
        )
    assert receipt["outputs"]["cigarettes_per_week"]["stored_per"] == "week"
    assert receipt["outputs"]["wine_litres"]["stored_per"] == "year"
    assert receipt["keys"]["tobacco"]["positive_share"] == pytest.approx(0.3)
    assert receipt["components"]["off_trade_alcohol_spending"]["weighted_total"] == (
        pytest.approx(weights @ np.array([750.0, 0.0, 0.0, 800.0]))
    )
    # The step writes only the engine's inputs: no spending, no total.
    assert list(quantities.columns) == [*levels, *resolved.draught]
    # Lottery Duty's base follows the National Lottery's stakes and every other
    # gambling base the betting and gaming stakes, so the household whose
    # other stakes are society lotteries carries none of them; the draught
    # share is the published one.
    lottery = np.array([30.0, 0.0, 0.0, 0.0])
    betting = np.array([0.0, 0.0, 0.0, 75.0])
    np.testing.assert_allclose(
        quantities["national_lottery_ticket_spending"],
        levels["national_lottery_ticket_spending"].annual
        * lottery
        / (weights @ lottery),
    )
    for column in (
        "remote_gaming_net_losses",
        "land_based_fixed_odds_betting_net_losses",
    ):
        np.testing.assert_allclose(
            quantities[column], levels[column].annual * betting / (weights @ betting)
        )
    assert receipt["keys"]["national_lottery"]["positive_share"] == pytest.approx(0.1)
    assert receipt["keys"]["betting_and_gaming"]["positive_share"] == pytest.approx(0.4)
    assert receipt["components"]["gambling_stakes"]["weighted_total"] == (
        pytest.approx(weights @ np.array([60.0, 0.0, 0.0, 100.0]))
    )
    assert (quantities["beer_draught_share"] == 0.25).all()
    assert receipt["draught_shares"]["beer_draught_share"]["share"] == 0.25


def test_published_on_trade_share_gives_each_channel_its_volume(monkeypatch) -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import (
        excise_levels,
        level_excise_quantities,
    )
    from test_support.microcosm_build.uk_excise_facts import (
        ON_TRADE_VOLUME_WEIGHTS,
        excise_declaration,
        patch_excise_facts,
    )

    patch_excise_facts(monkeypatch)
    resolved = excise_levels(
        excise_declaration(alcohol_volume_weights=ON_TRADE_VOLUME_WEIGHTS)
    )
    levels, volume = resolved.quantities, resolved.volume
    draws, weights = _excise_draws()

    quantities, receipt = level_excise_quantities(
        draws, levels=resolved, weights=weights
    )

    assert volume.on_trade_share == 0.25
    off = np.array([750.0, 0.0, 0.0, 800.0])
    on = np.array([200.0, 0.0, 300.0, 0.0])
    np.testing.assert_allclose(
        quantities["wine_litres"],
        levels["wine_litres"].annual
        * (0.75 * off / (weights @ off) + 0.25 * on / (weights @ on)),
    )
    assert receipt["alcohol_volume_weights"]["source_record_id"] == (
        "synthetic.alcohol_on_trade_share.all_alcohol.fy2024"
    )


def test_excise_quantities_step_is_a_no_op_when_undeclared() -> None:
    import dataclasses

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import lcfs_excise_quantities

    committed = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    stage = dataclasses.replace(
        committed,
        operations=tuple(
            operation
            for operation in committed.operations
            if operation.kind != "level_excise_quantities"
        ),
    )

    assert lcfs_excise_quantities(stage, pd.DataFrame(), weights=[], shares={}) == (
        None,
        None,
    )


def test_excise_quantities_step_needs_the_excise_shares(monkeypatch) -> None:
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.lcfs_consumption import lcfs_excise_quantities
    from test_support.microcosm_build.uk_excise_facts import (
        excise_declaration,
        patch_excise_facts,
    )

    patch_excise_facts(monkeypatch, excise_declaration())
    stage = load_country_spec("uk").sources.stage_map()["lcfs_consumption"]

    with pytest.raises(ValueError, match="excise shares"):
        lcfs_excise_quantities(stage, pd.DataFrame(), weights=[], shares={})


def test_stage_writes_the_engines_excise_inputs_when_declared(monkeypatch) -> None:
    """End to end: the step adds the engine's inputs and moves nothing else."""

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_CONSUMPTION_OUTPUT_COLUMNS,
        UK_LCFS_EXCISE_DECLARED_OUTPUTS,
        UK_LCFS_EXCISE_GAMBLING_OUTPUTS,
    )
    from microcosm.build.uk_runtime.stage_health import uk_stage_health_gate
    from test_support.microcosm_build.uk_excise_facts import (
        EXCISE_DECLARATION,
        excise_declaration,
        patch_excise_facts,
    )

    plain = _synthetic_lcfs_stage(excise=False)
    before = plain.transform(plain.frame).table("household")
    assert not set(UK_LCFS_EXCISE_DECLARED_OUTPUTS) & set(before.columns)
    patch_excise_facts(monkeypatch, excise_declaration())
    synthetic = _synthetic_lcfs_stage()
    result = synthetic.transform(synthetic.frame)

    out = result.table("household")
    weights = result.weights_for("household").values
    columns = [
        column
        for column in UK_LCFS_CONSUMPTION_OUTPUT_COLUMNS
        if column not in UK_LCFS_EXCISE_DECLARED_OUTPUTS
    ]
    pd.testing.assert_frame_equal(out[columns], before[columns])
    evidence = synthetic.transform.checkpoint_metadata()["evidence"]
    receipt = evidence["excise_quantities"]
    assert set(receipt["outputs"]) == {
        *EXCISE_DECLARATION["outputs"],
        *UK_LCFS_EXCISE_GAMBLING_OUTPUTS,
    }
    assert (out["beer_draught_share"] == 0.25).all()
    for column, entry in receipt["outputs"].items():
        per = 52 if entry["stored_per"] == "week" else 1
        assert weights @ out[column].to_numpy() * per == pytest.approx(
            entry["annual_level"]
        )
    assert receipt["period_type"] == "fiscal_year"
    assert receipt["weeks_per_year"] == 52
    gate = uk_stage_health_gate(
        evidence=evidence,
        stage="lcfs_consumption",
        check="excise_quantities",
        parameters={
            "stage": "lcfs_consumption",
            "check": "excise_quantities",
            "maximum_relative_deviation": 1e-9,
            "maximum_parent_residual_share": 0.01,
            "required_support_band": "30+",
        },
    )
    assert gate.passed, gate.failures


def test_stage_tops_up_the_gambling_keys_when_declared(monkeypatch) -> None:
    """End to end: the top-up re-keys the gambling bases and moves nothing else."""

    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_CONSUMPTION_OUTPUT_COLUMNS,
        UK_LCFS_EXCISE_GAMBLING_OUTPUTS,
    )
    from microcosm.build.uk_runtime.stage_health import uk_stage_health_gate
    from test_support.microcosm_build.uk_excise_facts import (
        excise_declaration,
        patch_excise_facts,
    )
    from test_support.microcosm_build.uk_gambling_participation_facts import (
        participation_declaration,
        patch_gambling_participation_facts,
    )

    patch_excise_facts(monkeypatch, excise_declaration())
    plain = _synthetic_lcfs_stage(gambling=False)
    before = plain.transform(plain.frame).table("household")
    patch_gambling_participation_facts(monkeypatch, participation_declaration())
    synthetic = _synthetic_lcfs_stage()
    result = synthetic.transform(synthetic.frame)

    out = result.table("household")
    weights = result.weights_for("household").values
    assert list(out.columns) == list(before.columns)
    unchanged = [
        column
        for column in before.columns
        if column not in UK_LCFS_EXCISE_GAMBLING_OUTPUTS
    ]
    # The spend columns and the alcohol and tobacco inputs among them.
    assert set(UK_LCFS_CONSUMPTION_OUTPUT_COLUMNS) & set(unchanged)
    pd.testing.assert_frame_equal(out[unchanged], before[unchanged])
    evidence = synthetic.transform.checkpoint_metadata()["evidence"]
    for column in UK_LCFS_EXCISE_GAMBLING_OUTPUTS:
        level = evidence["excise_quantities"]["outputs"][column]["annual_level"]
        assert weights @ out[column].to_numpy() == pytest.approx(level)
        assert (out[column] > 0).mean() > (before[column] > 0).mean()
    # The two gambling classifiers and stake models follow the gas payer's
    # (the TV licence flag's record is among the earlier ones, microcosm#2040).
    assert len(synthetic.transform.fit_weight_records) == 12
    assert synthetic.transform.fit_weight_records[-1].fit_name.endswith(
        ":betting_and_gaming_participation_stake"
    )
    for check, parameters in (
        (
            "gambling_participation",
            {
                "maximum_stratum_shortfall": 0.01,
                "amount_scale_bounds": [0.3, 2.5],
                "required_support_band": "30+",
            },
        ),
        (
            "excise_quantities",
            {"maximum_parent_residual_share": 0.01, "required_support_band": "30+"},
        ),
    ):
        gate = uk_stage_health_gate(
            evidence=evidence,
            stage="lcfs_consumption",
            check=check,
            parameters={
                "stage": "lcfs_consumption",
                "check": check,
                "maximum_relative_deviation": 1e-9,
                **parameters,
            },
        )
        assert gate.passed, gate.failures


def test_gambling_participation_needs_the_excise_levelling(monkeypatch) -> None:
    from test_support.microcosm_build.uk_gambling_participation_facts import (
        participation_declaration,
        patch_gambling_participation_facts,
    )

    patch_gambling_participation_facts(monkeypatch, participation_declaration())
    synthetic = _synthetic_lcfs_stage(excise=False)
    with pytest.raises(ValueError, match="re-keys level_excise_quantities"):
        synthetic.transform(synthetic.frame)


def test_gambling_features_take_the_stakes_out_of_recreation() -> None:
    # P609 holds the stakes, so a recorded stake would raise the recreation
    # that predicts it (Vahid's review of microcosm#1381, round 4).
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_GAMBLING_SHARE,
        UK_LCFS_GAMBLING_SPENDING,
        UK_LCFS_RECREATION_NET_OF_STAKES,
        gambling_participation_features,
    )

    targets = UK_LCFS_CONSUMPTION_TARGET_COLUMNS
    donor_encoded = pd.DataFrame(
        {
            "age": [30.0, 60.0],
            "region": [1.0, 2.0],
            **{c: [10.0 * (i + 1), 20.0 * (i + 1)] for i, c in enumerate(targets)},
        },
        index=[7, 9],
    )
    donor_spending = pd.DataFrame({UK_LCFS_GAMBLING_SPENDING: [5.0, 0.0]}, index=[7, 9])
    recipient_encoded = pd.DataFrame(
        {"age": [40.0, 50.0, 70.0], "region": [3.0, 1.0, 2.0]}
    )
    drawn = pd.DataFrame(
        {
            **{c: [1.0, 2.0, 3.0] for c in targets},
            "recreation_consumption": [40.0, 8.0, 12.0],
            UK_LCFS_GAMBLING_SHARE: [0.25, 0.0, 1.5],
        }
    )

    donor, recipient = gambling_participation_features(
        donor_encoded,
        donor_spending,
        recipient_encoded,
        drawn,
        predictors=["age", "region"],
    )

    # The fits read the columns by position, so both sides list them alike.
    assert list(donor.columns) == list(recipient.columns)
    assert "recreation_consumption" not in donor.columns
    np.testing.assert_allclose(
        donor[UK_LCFS_RECREATION_NET_OF_STAKES],
        donor_encoded["recreation_consumption"].to_numpy() - [5.0, 0.0],
    )
    # The frame's stakes are its drawn share of its drawn recreation, the
    # share held to [0, 1].
    np.testing.assert_allclose(
        recipient[UK_LCFS_RECREATION_NET_OF_STAKES], [30.0, 8.0, 0.0]
    )
    np.testing.assert_allclose(recipient[targets[0]], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(recipient["age"], [40.0, 50.0, 70.0])


def test_gambling_bases_are_receipts_over_rates_with_betting_split_by_yield(
    monkeypatch,
) -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_EXCISE_GAMBLING_OUTPUTS,
        UK_LCFS_GENERAL_BETTING_OUTPUTS,
        excise_levels,
    )
    from test_support.microcosm_build.uk_excise_facts import (
        excise_declaration,
        patch_excise_facts,
    )

    patch_excise_facts(monkeypatch)
    resolved = excise_levels(excise_declaration())
    levels = resolved.quantities

    # A single-duty base is the duty's receipts over its rate; Machine Games
    # Duty's bands come from their liabilities; Gaming Duty's from the
    # engine's effective-rate proxy.
    assert levels["remote_gaming_net_losses"].annual == pytest.approx(2.1e6 / 0.21)
    assert levels["national_lottery_ticket_spending"].annual == pytest.approx(
        1.2e6 / 0.12
    )
    assert levels["machine_games_standard_rate_net_takings"].annual == pytest.approx(
        6.0e5 / 0.20
    )
    assert levels["land_based_casino_net_losses"].annual == pytest.approx(
        2.0e5 / 0.235487
    )
    # General Betting Duty's base, its receipts over the fixed-odds rate, is
    # split by yield: over the counter 4, remote fixed odds 4 (a quarter of
    # remote betting yield is horse racing), exchange 1 and pools 0.6 + 0.4.
    base = 1.5e6 / 0.15
    assert [levels[column].annual for column in UK_LCFS_GENERAL_BETTING_OUTPUTS] == (
        pytest.approx([0.4 * base, 0.1 * base, 0.3 * base, 0.1 * base, 0.1 * base])
    )
    horse = levels["remote_uk_horseracing_betting_net_losses"].receipt
    assert horse["remote_horse_racing_share"] == pytest.approx(0.25)
    assert horse["split_by"]["remote_horses"]["geography_id"] == "K03000001"
    # Lottery Duty's base is shared by the National Lottery's stakes, every
    # other base by the betting and gaming stakes.
    assert {
        column: levels[column].key
        for column in UK_LCFS_EXCISE_GAMBLING_OUTPUTS
        if levels[column].key != "betting_and_gaming"
    } == {"national_lottery_ticket_spending": "national_lottery"}
    # Spread betting has no published base and stays at the engine's zero.
    assert "financial_spread_betting_net_losses" not in levels
    assert "other_spread_betting_net_losses" not in levels
    # Draught relief: the draught-only and the draught-and-small-producer rows
    # over all of the product's clearances.
    assert resolved.draught["beer_draught_share"]["share"] == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda d: d["gambling"]["rates"].pop("casino"), "gambling rates must be"),
        (lambda d: d["gambling"].pop("yield"), "gambling must declare"),
        (lambda d: d["gambling"].update(receipts=["x"]), "receipts is not a mapping"),
        # A series' own dimensions narrow its rows: there is no accrued series.
        (
            lambda d: d["gambling"]["receipts"].update(
                dimensions={"accounting_basis": "accrual"}
            ),
            "expected one",
        ),
        (
            lambda d: d["gambling"]["rates"]["lottery"].update(value=12.0),
            r"outside \(0, 1\]",
        ),
        (
            lambda d: d["gambling"]["rates"]["bingo"].pop("parameter_path"),
            "engine parameter",
        ),
        (
            lambda d: d["draught_shares"].update(
                wine_draught_share=d["draught_shares"]["beer_draught_share"]
            ),
            "cannot write",
        ),
        (
            lambda d: d["draught_shares"]["beer_draught_share"].update(unit="litre"),
            "must be declared in",
        ),
        (
            lambda d: d["draught_shares"]["beer_draught_share"].update(numerator=[]),
            "declares no numerator",
        ),
    ],
)
def test_gambling_and_draught_declarations_are_held_to_the_step(
    monkeypatch, change, match
) -> None:
    from microcosm.build.uk_runtime.lcfs_consumption import excise_levels
    from test_support.microcosm_build.uk_excise_facts import (
        excise_declaration,
        patch_excise_facts,
    )

    patch_excise_facts(monkeypatch)
    declaration = excise_declaration()
    change(declaration)

    with pytest.raises(ValueError, match=match):
        excise_levels(declaration)


# --- the stage shares the columns it leaves unchanged ------------------------


def _sharing_frame():
    return with_receipts(
        with_platform_independent_floats(_synthetic_lcfs_stage().frame)
    )


#: The sweeps the recipient energy rake makes in the step below, in place of
#: the declared 200, which take most of the stage's run time.
_SHARING_ENERGY_RAKE_SWEEPS = 10


def _impute_consumption(frame):
    import dataclasses

    transform = _synthetic_lcfs_stage().transform
    transform.stage = dataclasses.replace(
        transform.stage,
        operations=tuple(
            dataclasses.replace(
                operation,
                parameters={
                    **operation.parameters,
                    "iterations": _SHARING_ENERGY_RAKE_SWEEPS,
                },
            )
            if operation.kind == "iterative_proportional_fit"
            and "region" in operation.parameters["margins"]
            else operation
            for operation in transform.stage.operations
        ),
    )
    return transform(frame)


#: The committed stage on synthetic inputs (``_synthetic_lcfs_stage``), its
#: recipient energy rake shortened. It also runs ``derive_energy_from_lcfs``,
#: on the household table the donor cleaning builds from the LCFS tab rather
#: than on a frame's table, so only the digest sees its values. The stage fits
#: models, so its digest is recorded per machine. Its totals and rake factors
#: come from ``np.dot``, whose last bit can differ between Apple silicon chips,
#: so its result's floats are rounded before they are digested. It adds the
#: spending columns to the household table and the car attributes to the
#: person table.
_SHARING_STEPS = {
    "lcfs_consumption.UKLCFSConsumptionStageTransform.__call__": SharingStep(
        run=_impute_consumption,
        source=_sharing_frame,
        digest=on_this_machine(
            "53df5f45cfa5f0271a4a4709946b6e590be2bd34602eefb882217d881f825824"
        ),
        digest_rounded=True,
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


def _dot_moved_one_place(towards: float):
    """``np.dot``, with each floating-point result moved one place in its last
    bit towards ``towards``."""

    unchanged_dot = np.dot

    def moved_dot(*arguments, **keywords):
        product = unchanged_dot(*arguments, **keywords)
        if np.asarray(product).dtype.kind == "f":
            return np.nextafter(product, towards)
        return product

    return moved_dot


@pytest.mark.parametrize("towards", (np.inf, -np.inf), ids=("up", "down"))
def test_lcfs_digest_is_the_same_when_dot_products_move_one_place(
    monkeypatch, towards
) -> None:
    """The stage's totals and rake factors come from ``np.dot``, which NumPy
    computes with the BLAS library it was built with. That library can add in
    another order on another Apple silicon chip under the same library
    versions, and the recorded digest differed on one such machine. A one-place
    change in every dot product must leave the digest the test checks as it is.
    """

    step = _SHARING_STEPS["lcfs_consumption.UKLCFSConsumptionStageTransform.__call__"]
    unchanged_digest = step.contents_sha256(step.run(step.source()))
    monkeypatch.setattr(np, "dot", _dot_moved_one_place(towards))
    moved_digest = step.contents_sha256(step.run(step.source()))
    assert moved_digest == unchanged_digest
