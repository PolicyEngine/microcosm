"""Properties of the declared donor aging kernel (``microcosm.build.donor_aging``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from microcosm.build.donor_aging import (
    DONOR_AGING_ATTR,
    LEG_NEGATIVE,
    LEG_POSITIVE,
    LEG_SIGNED,
    POSITIVE_PART_OF_EACH,
    POSITIVE_PART_OF_SUM,
    RECEIPT_MIN_RECORDS,
    SIGNED_FACTOR_REVIEW,
    SIGNED_FACTOR_REVIEW_RANGE,
    AgingGroup,
    AnchorLeg,
    ComponentFollowRule,
    DonorAgingError,
    DonorAgingPlan,
    FollowRule,
    IndexLeg,
    RatioFollowRule,
    RatioTerm,
    ResidualLeg,
    age_donor,
    band_record_count,
    leg_level_scales,
    weighted_leg_level,
)

# Donor amounts are dollars and cents, with many zeros.
_AMOUNT = st.one_of(
    st.just(0.0),
    st.integers(min_value=-100_000_000, max_value=100_000_000).map(lambda c: c / 100.0),
)
_FACTOR = st.floats(min_value=0.05, max_value=20.0)
_LEVEL = st.floats(min_value=1.0, max_value=1e6)


@st.composite
def _donor(draw, columns: tuple[str, ...], min_size: int = 1, max_size: int = 40):
    size = draw(st.integers(min_value=min_size, max_value=max_size))
    data = {
        column: np.asarray(draw(st.lists(_AMOUNT, min_size=size, max_size=size)))
        for column in columns
    }
    weights = np.asarray(
        draw(
            st.lists(
                st.floats(min_value=0.5, max_value=500.0), min_size=size, max_size=size
            )
        )
    )
    return pd.DataFrame(data), weights


def _plan(groups, follows=(), unaged=None) -> DonorAgingPlan:
    return DonorAgingPlan(
        plan_id="test-plan",
        to_period=2024,
        groups=tuple(groups),
        follows=tuple(follows),
        unaged=dict(unaged or {}),
    )


def _age(frame, weights, plan):
    return age_donor(
        frame, weights=weights, plan=plan, columns=list(plan.declared_columns())
    )


def _close(a, b) -> bool:
    return bool(np.allclose(a, b, rtol=1e-9, atol=1e-9))


@settings(max_examples=150, deadline=None)
@given(_donor(("a", "b", "c")))
def test_unit_factors_leave_the_donor_unchanged(donor):
    frame, weights = donor
    plan = _plan(
        [
            AgingGroup("ab", ("a", "b"), (IndexLeg(LEG_SIGNED, 1.0),)),
        ],
        follows=[FollowRule("c", "a")],
    )
    aged, _ = _age(frame, weights, plan)
    for column in ("a", "b", "c"):
        assert _close(aged[column], frame[column])


@settings(max_examples=200, deadline=None)
@given(_donor(("a", "b")), _FACTOR, _FACTOR)
def test_each_value_takes_its_record_leg_factor(donor, f_pos, f_neg):
    frame, weights = donor
    plan = _plan(
        [
            AgingGroup(
                "ab",
                ("a", "b"),
                (IndexLeg(LEG_POSITIVE, f_pos), IndexLeg(LEG_NEGATIVE, f_neg)),
            )
        ]
    )
    aged, _ = _age(frame, weights, plan)
    total = frame["a"].to_numpy() + frame["b"].to_numpy()
    expected = np.where(total > 0, f_pos, np.where(total < 0, f_neg, f_pos))
    for column in ("a", "b"):
        raw = frame[column].to_numpy()
        assert _close(aged[column], raw * expected)
        # Zeros stay zero and signs do not change.
        assert np.array_equal(np.sign(aged[column]), np.sign(raw))


@settings(max_examples=200, deadline=None)
@given(_donor(("a",)), _FACTOR, _FACTOR)
def test_each_leg_total_moves_by_its_factor(donor, f_pos, f_neg):
    frame, weights = donor
    plan = _plan(
        [
            AgingGroup(
                "a",
                ("a",),
                (IndexLeg(LEG_POSITIVE, f_pos), IndexLeg(LEG_NEGATIVE, f_neg)),
            )
        ]
    )
    aged, _ = _age(frame, weights, plan)
    raw = frame["a"].to_numpy()
    for mask, factor in ((raw > 0, f_pos), (raw < 0, f_neg)):
        assert np.isclose(
            weights[mask] @ aged["a"].to_numpy()[mask],
            factor * (weights[mask] @ raw[mask]),
            rtol=1e-9,
            atol=1e-6,
        )


@settings(max_examples=200, deadline=None)
@given(_donor(("a", "b")), _LEVEL, _LEVEL)
def test_anchor_gives_the_published_level_per_carrier(donor, pos_level, neg_level):
    frame, weights = donor
    total = frame["a"].to_numpy() + frame["b"].to_numpy()
    assume((total > 0).any() and (total < 0).any())
    plan = _plan(
        [
            AgingGroup(
                "ab",
                ("a", "b"),
                (
                    AnchorLeg(LEG_POSITIVE, pos_level),
                    AnchorLeg(LEG_NEGATIVE, neg_level),
                ),
            )
        ]
    )
    aged, receipt = _age(frame, weights, plan)
    aged_total = aged["a"].to_numpy() + aged["b"].to_numpy()
    for leg, level in ((LEG_POSITIVE, pos_level), (LEG_NEGATIVE, neg_level)):
        aged_level, _, _ = weighted_leg_level(aged_total, weights, leg)
        assert aged_level == pytest.approx(level, rel=1e-9)
    assert receipt["groups"][0]["legs"][0]["basis"] == "anchor"


@settings(max_examples=150, deadline=None)
@given(
    _donor(("a",)),
    st.tuples(st.sampled_from((-1.0, 1.0)), _LEVEL).map(lambda t: t[0] * t[1]),
)
def test_signed_anchor_gives_the_published_net_per_nonzero_record(donor, level):
    frame, weights = donor
    raw = frame["a"].to_numpy()
    donor_level, _, _ = weighted_leg_level(raw, weights, LEG_SIGNED)
    assume(donor_level is not None and abs(donor_level) > 1e-3)
    assume(np.sign(level) == np.sign(donor_level))
    plan = _plan([AgingGroup("a", ("a",), (AnchorLeg(LEG_SIGNED, level),))])
    aged, _ = _age(frame, weights, plan)
    aged_level, _, _ = weighted_leg_level(aged["a"].to_numpy(), weights, LEG_SIGNED)
    assert aged_level == pytest.approx(level, rel=1e-9)


def _assert_signed_gross_detail(leg, raw, aged, weights, counted):
    """The rule for a signed leg's gross detail, checked against the arrays."""

    signs = {LEG_POSITIVE: raw > 0, LEG_NEGATIVE: raw < 0}
    counts = {sign: int(mask.sum()) for sign, mask in signs.items()}
    counted_counts = {sign: int((mask & counted).sum()) for sign, mask in signs.items()}
    withheld = min(counted_counts.values()) < RECEIPT_MIN_RECORDS
    few_records = min(counts.values()) < RECEIPT_MIN_RECORDS
    for sign in (LEG_POSITIVE, LEG_NEGATIVE):
        gross = leg["gross"][sign]
        if few_records:
            # A sign at or above the floor keeps no count: with the leg's
            # own count, it would give the small sign back by difference.
            assert gross["records"] == (
                band_record_count(counts[sign])
                if counts[sign] < RECEIPT_MIN_RECORDS
                else None
            )
        else:
            assert gross["records"] == counts[sign]
        if withheld:
            assert gross["weighted_carriers"] is None
            assert gross["level_before"] is None
            assert gross["level_after"] is None
            continue
        before, weight, _ = weighted_leg_level(raw, weights, sign)
        after, _, _ = weighted_leg_level(aged, weights, sign)
        assert gross["weighted_carriers"] == pytest.approx(weight, rel=1e-12)
        assert gross["level_before"] == pytest.approx(before, rel=1e-9)
        assert gross["level_after"] == pytest.approx(after, rel=1e-9)


@settings(max_examples=200, deadline=None)
@given(
    _donor(("a",), min_size=10, max_size=60),
    st.tuples(st.sampled_from((-1.0, 1.0)), _LEVEL).map(lambda t: t[0] * t[1]),
    _FACTOR,
    st.randoms(use_true_random=False),
)
def test_signed_legs_give_gross_levels_and_mark_factors_out_of_range(
    donor, level, index_factor, random
):
    frame, weights = donor
    raw = frame["a"].to_numpy()
    donor_level, _, _ = weighted_leg_level(raw, weights, LEG_SIGNED)
    assume(donor_level is not None and abs(donor_level) > 1e-3)
    assume(np.sign(level) == np.sign(donor_level))
    # Rows that do not stand for one unit (synthetic records) still age, but
    # do not count toward the receipt's floor.
    counted = np.array([random.random() < 0.8 for _ in range(len(raw))], dtype=bool)
    low, high = SIGNED_FACTOR_REVIEW_RANGE
    for leg_rule in (AnchorLeg(LEG_SIGNED, level), IndexLeg(LEG_SIGNED, index_factor)):
        plan = _plan([AgingGroup("a", ("a",), (leg_rule,))])
        aged, receipt = age_donor(
            frame,
            weights=weights,
            plan=plan,
            columns=["a"],
            disclosure_records=counted,
        )
        leg = receipt["groups"][0]["legs"][0]
        _assert_signed_gross_detail(leg, raw, aged["a"].to_numpy(), weights, counted)
        disclosed = int(((raw != 0) & counted).sum()) >= RECEIPT_MIN_RECORDS
        assert (leg["donor_level_before"] is not None) == disclosed
        factor = leg["factor"]
        if leg["basis"] != "index":
            assert (factor is not None) == disclosed
        out_of_range = factor is not None and not low <= factor <= high
        # Only a factor that depends on the donor is marked, and the mark
        # never stops the aging.
        marked = out_of_range and leg["basis"] != "index"
        assert leg["review"] == ([SIGNED_FACTOR_REVIEW] if marked else [])
    assert receipt["signed_factor_review_range"] == [low, high]


def test_rows_that_do_not_count_cannot_open_a_cell_alone():
    # Twelve positive records stand for one return each; twelve negative ones
    # are synthetic records made from aggregate rows, with one regular record.
    values = [300.0] * 12 + [-200.0] * 13
    counted = np.array([True] * 12 + [False] * 12 + [True])
    frame = pd.DataFrame({"a": values})
    plan = _plan([AgingGroup("a", ("a",), (AnchorLeg(LEG_SIGNED, 150.0),))])
    aged, receipt = age_donor(
        frame,
        weights=np.ones(len(values)),
        plan=plan,
        columns=["a"],
        disclosure_records=counted,
    )
    leg = receipt["groups"][0]["legs"][0]
    # The leg as a whole has 13 counted records, so it is disclosed.
    assert leg["records"] == 25
    assert leg["factor"] is not None
    # Its negative sign has one counted record: no level of either sign.
    assert leg["gross"][LEG_NEGATIVE]["records"] == 13
    assert leg["gross"][LEG_POSITIVE]["records"] == 12
    for sign in (LEG_POSITIVE, LEG_NEGATIVE):
        assert leg["gross"][sign]["level_before"] is None
    # The rows still age.
    assert aged["a"].iloc[-1] == pytest.approx(-200.0 * leg["factor"])

    # A whole leg of uncounted rows withholds its level and its anchor factor.
    plan = _plan([AgingGroup("a", ("a",), (AnchorLeg(LEG_POSITIVE, 600.0),))])
    frame = pd.DataFrame({"a": [300.0] * 12})
    _, receipt = age_donor(
        frame,
        weights=np.ones(12),
        plan=plan,
        columns=["a"],
        disclosure_records=np.zeros(12, dtype=bool),
    )
    leg = receipt["groups"][0]["legs"][0]
    assert leg["records"] == 12
    assert leg["donor_level_before"] is None
    assert leg["factor"] is None


@pytest.mark.parametrize(
    "mask",
    [np.ones(3, dtype=bool), np.array([1, 0, 1, 0]), [True, False, None, True]],
)
def test_disclosure_records_must_be_one_boolean_per_row(mask):
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    plan = _plan([AgingGroup("a", ("a",), (IndexLeg(LEG_POSITIVE, 2.0),))])
    with pytest.raises(DonorAgingError, match="disclosure_records"):
        age_donor(
            frame,
            weights=np.ones(4),
            plan=plan,
            columns=["a"],
            disclosure_records=mask,
        )


def test_withheld_columns_show_no_level_however_many_records_they_have():
    frame = pd.DataFrame({name: [100.0] * 20 for name in "abc"})
    plan = _plan(
        [
            AgingGroup("a", ("a",), (AnchorLeg(LEG_POSITIVE, 300.0),)),
            AgingGroup("b", ("b",), (AnchorLeg(LEG_POSITIVE, 300.0),)),
        ],
        follows=(FollowRule("c", "a"),),
    )

    def age(**kwargs):
        return age_donor(
            frame, weights=np.ones(20), plan=plan, columns=list("abc"), **kwargs
        )

    aged, receipt = age(withheld_columns=["a", "c"])
    full, _ = age()
    pd.testing.assert_frame_equal(aged, full)
    hidden, shown = (group["legs"][0] for group in receipt["groups"])
    for name in ("weighted_carriers", "donor_level_before", "donor_level_after"):
        assert hidden[name] is None and shown[name] > 0
    assert hidden["factor"] is None and shown["factor"] == 3
    assert receipt["follows"][0]["mass_ratio"] is None
    assert receipt["withheld_columns"] == ["a", "c"]
    with pytest.raises(DonorAgingError, match="undeclared"):
        age(withheld_columns=["d"])


def test_a_net_anchor_that_triples_both_signs_is_marked():
    values = [300.0] * 12 + [-200.0] * 12
    frame = pd.DataFrame({"a": values})
    weights = np.ones(len(values))
    # The donor's net per carrier is 50; the published net is 150.
    plan = _plan([AgingGroup("a", ("a",), (AnchorLeg(LEG_SIGNED, 150.0),))])
    aged, receipt = _age(frame, weights, plan)
    leg = receipt["groups"][0]["legs"][0]
    assert leg["factor"] == pytest.approx(3.0)
    assert leg["review"] == [SIGNED_FACTOR_REVIEW]
    assert leg["gross"][LEG_POSITIVE]["level_before"] == pytest.approx(300.0)
    assert leg["gross"][LEG_POSITIVE]["level_after"] == pytest.approx(900.0)
    assert leg["gross"][LEG_NEGATIVE]["level_before"] == pytest.approx(200.0)
    assert leg["gross"][LEG_NEGATIVE]["level_after"] == pytest.approx(600.0)
    assert aged["a"].tolist() == [900.0] * 12 + [-600.0] * 12

    # The same factor from an index is not marked: it does not depend on the
    # donor.
    plan = _plan([AgingGroup("a", ("a",), (IndexLeg(LEG_SIGNED, 3.0),))])
    _, receipt = _age(frame, weights, plan)
    assert receipt["groups"][0]["legs"][0]["review"] == []


def test_signed_gross_detail_withholds_a_small_sign():
    values = [300.0] * 12 + [-200.0] * 2
    frame = pd.DataFrame({"a": values})
    plan = _plan([AgingGroup("a", ("a",), (AnchorLeg(LEG_SIGNED, 250.0),))])
    _, receipt = _age(frame, np.ones(len(values)), plan)
    leg = receipt["groups"][0]["legs"][0]
    assert leg["records"] == 14
    assert leg["gross"][LEG_NEGATIVE]["records"] == "<3"
    assert leg["gross"][LEG_POSITIVE]["records"] is None
    for sign in (LEG_POSITIVE, LEG_NEGATIVE):
        assert leg["gross"][sign]["level_before"] is None
        assert leg["gross"][sign]["weighted_carriers"] is None


def test_a_signed_residual_counts_its_negative_records():
    # Ordinary dividends (q + n) anchor; n is the residual and is negative on
    # some records, as the archived generator left non-qualified dividends.
    q = [100.0] * 30 + [50.0] * 4
    n = [40.0] * 30 + [-10.0] * 4
    frame = pd.DataFrame({"q": q, "n": n})
    plan = _plan(
        [
            AgingGroup("q", ("q",), (IndexLeg(LEG_POSITIVE, 1.1),)),
            AgingGroup(
                "n",
                ("n",),
                (
                    ResidualLeg(
                        LEG_SIGNED,
                        parent_members=("q", "n"),
                        parent_leg=LEG_POSITIVE,
                        parent_level=150.0,
                    ),
                ),
            ),
        ]
    )
    _, receipt = _age(frame, np.ones(len(q)), plan)
    leg = receipt["groups"][1]["legs"][0]
    assert leg["basis"] == "residual"
    assert leg["gross"][LEG_NEGATIVE]["records"] == "3-9"
    assert leg["gross"][LEG_POSITIVE]["records"] is None


@settings(max_examples=200, deadline=None)
@given(_donor(("q", "n")), _LEVEL, _LEVEL)
def test_residual_brings_its_parent_to_the_published_level(
    donor, q_level, parent_level
):
    frame, weights = donor
    frame["q"] = frame["q"].abs()
    assume((frame["q"] > 0).any())
    plan = _plan(
        [
            AgingGroup("q", ("q",), (AnchorLeg(LEG_POSITIVE, q_level),)),
            AgingGroup(
                "n",
                ("n",),
                (
                    ResidualLeg(
                        LEG_SIGNED,
                        parent_members=("q", "n"),
                        parent_leg=LEG_POSITIVE,
                        parent_level=parent_level,
                    ),
                ),
            ),
        ]
    )
    try:
        aged, _ = _age(frame, weights, plan)
    except DonorAgingError:
        # The parent's other member can already exceed the parent's level,
        # so no positive factor exists; the kernel refuses that case.
        assume(False)
    parent_raw = frame["q"].to_numpy() + frame["n"].to_numpy()
    mask = parent_raw > 0
    parent_aged = aged["q"].to_numpy() + aged["n"].to_numpy()
    level = (weights[mask] @ parent_aged[mask]) / weights[mask].sum()
    assert level == pytest.approx(parent_level, rel=1e-6)


@settings(max_examples=200, deadline=None)
@given(_donor(("base", "child")), _FACTOR, _FACTOR)
def test_follower_keeps_its_ratio_to_its_base(donor, f_pos, f_neg):
    frame, weights = donor
    plan = _plan(
        [
            AgingGroup(
                "base",
                ("base",),
                (IndexLeg(LEG_POSITIVE, f_pos), IndexLeg(LEG_NEGATIVE, f_neg)),
            )
        ],
        follows=[FollowRule("child", "base")],
    )
    aged, _ = _age(frame, weights, plan)
    base = frame["base"].to_numpy()
    child = frame["child"].to_numpy()
    on_base = base != 0
    assert _close(
        aged["child"].to_numpy()[on_base] * base[on_base],
        child[on_base] * aged["base"].to_numpy()[on_base],
    )
    # Where the base is zero, the child takes its base's factor for its sign.
    off = ~on_base
    expected = np.where(child[off] > 0, f_pos, f_neg) * child[off]
    assert _close(aged["child"].to_numpy()[off], expected)


def test_components_each_take_their_own_base_factor():
    frame = pd.DataFrame(
        {
            "p": [10.0, -4.0, 0.0, 5.0],
            "s": [3.0, 2.0, -6.0, 0.0],
            "passive": [7.0, 1.0, -2.0, 8.0],
            "_passive_p": [5.0, -1.0, 0.0, 8.0],
            "_passive_s": [2.0, 2.0, -2.0, 0.0],
        }
    )
    plan = _plan(
        [
            AgingGroup(
                "p", ("p",), (IndexLeg(LEG_POSITIVE, 2.0), IndexLeg(LEG_NEGATIVE, 3.0))
            ),
            AgingGroup(
                "s", ("s",), (IndexLeg(LEG_POSITIVE, 5.0), IndexLeg(LEG_NEGATIVE, 7.0))
            ),
        ],
        follows=[
            ComponentFollowRule("passive", (("_passive_p", "p"), ("_passive_s", "s")))
        ],
    )
    aged, receipt = _age(frame, np.ones(4), plan)
    # Record 4 has p > 0 and s == 0; its s component is zero, so no fallback.
    assert list(aged["passive"]) == [5 * 2 + 2 * 5, -1 * 3 + 2 * 5, -2 * 7, 8 * 2]
    assert receipt["follows"][0]["kind"] == "components"


def test_components_that_do_not_sum_to_the_column_are_refused():
    frame = pd.DataFrame({"p": [1.0], "passive": [2.0], "_c": [1.0]})
    plan = _plan(
        [AgingGroup("p", ("p",), (IndexLeg(LEG_SIGNED, 2.0),))],
        follows=[ComponentFollowRule("passive", (("_c", "p"),))],
    )
    with pytest.raises(DonorAgingError, match="do not sum"):
        _age(frame, np.ones(1), plan)


def test_ratio_follow_of_sum_scales_with_the_positive_part():
    frame = pd.DataFrame(
        {
            "se": [100.0, 100.0, -50.0, 0.0],
            "rent": [0.0, -80.0, 20.0, 10.0],
            "flag": [1, 1, 1, 0],
            "w2": [30.0, 6.0, 0.0, 4.0],
        }
    )
    plan = _plan(
        [
            AgingGroup("se", ("se",), (IndexLeg(LEG_SIGNED, 2.0),)),
            AgingGroup("rent", ("rent",), (IndexLeg(LEG_SIGNED, 0.5),)),
        ],
        follows=[
            RatioFollowRule(
                "w2",
                (RatioTerm(("se",), flag="flag"), RatioTerm(("rent",), flag="flag")),
                positive_part=POSITIVE_PART_OF_SUM,
            )
        ],
    )
    aged, _ = _age(frame, np.ones(4), plan)
    # Record 1: Q 100 -> 200. Record 2: Q 20 -> 200 - 40 = 160.
    # Record 3: Q -30, no change. Record 4: the flag gates every term.
    assert list(aged["w2"]) == [60.0, 6.0 * 8.0, 0.0, 4.0]


def test_ratio_follow_reads_a_flag_that_is_an_unaged_output():
    frame = pd.DataFrame(
        {
            "se": [100.0, 100.0, -50.0, 0.0],
            "rent": [0.0, -80.0, 20.0, 10.0],
            "flag": [1, 1, 1, 0],
            "w2": [30.0, 6.0, 0.0, 4.0],
        }
    )
    plan = _plan(
        [
            AgingGroup("se", ("se",), (IndexLeg(LEG_SIGNED, 2.0),)),
            AgingGroup("rent", ("rent",), (IndexLeg(LEG_SIGNED, 0.5),)),
        ],
        follows=[
            RatioFollowRule(
                "w2",
                (RatioTerm(("se",), flag="flag"), RatioTerm(("rent",), flag="flag")),
            )
        ],
        unaged={"flag": "structural: a qualification flag"},
    )
    aged, _ = _age(frame, np.ones(4), plan)
    assert list(aged["w2"]) == [60.0, 6.0 * 8.0, 0.0, 4.0]
    assert list(aged["flag"]) == [1, 1, 1, 0]


def test_ratio_follow_of_each_reads_a_before_column():
    frame = pd.DataFrame(
        {
            "nq": [10.0, -5.0],
            "ps": [0.0, 40.0],
            "_ps_drawn_from": [0.0, 20.0],
            "reit": [3.0, 4.0],
        }
    )
    plan = _plan(
        [
            AgingGroup("nq", ("nq",), (IndexLeg(LEG_SIGNED, 2.0),)),
            AgingGroup("ps", ("ps",), (IndexLeg(LEG_SIGNED, 1.5),)),
        ],
        follows=[
            RatioFollowRule(
                "reit",
                (RatioTerm(("nq",)), RatioTerm(("ps",), before="_ps_drawn_from")),
                positive_part=POSITIVE_PART_OF_EACH,
            )
        ],
    )
    aged, receipt = _age(frame, np.ones(2), plan)
    # Record 1: nq 10 -> 20. Record 2: only the ps term is positive; it was
    # drawn from 20, which grows by the ps factor to 30.
    assert list(aged["reit"]) == [6.0, 6.0]
    assert receipt["follows"][0]["fallback_records"] == "<3"

    # Where every base of a term is zero, its before value takes the first
    # base's group factor for its own sign.
    frame.loc[1, "ps"] = 0.0
    aged, _ = _age(frame, np.ones(2), plan)
    assert list(aged["reit"]) == [6.0, 6.0]


def test_cancelled_records_keep_a_zero_sum():
    frame = pd.DataFrame({"st": [5.0, 3.0], "lt": [-5.0, 1.0]})
    plan = _plan(
        [
            AgingGroup(
                "gains",
                ("st", "lt"),
                (IndexLeg(LEG_POSITIVE, 1.5), IndexLeg(LEG_NEGATIVE, 1.2)),
            )
        ]
    )
    aged, receipt = _age(frame, np.ones(2), plan)
    assert list(aged["st"]) == [7.5, 4.5]
    assert list(aged["lt"]) == [-7.5, 1.5]
    assert receipt["groups"][0]["cancelled_records"] == "<3"


def test_receipt_withholds_levels_of_small_legs():
    values = [1000.0] * 12 + [-50.0] * 4
    frame = pd.DataFrame({"a": values})
    plan = _plan(
        [
            AgingGroup(
                "a",
                ("a",),
                (AnchorLeg(LEG_POSITIVE, 2000.0), IndexLeg(LEG_NEGATIVE, 1.1)),
            )
        ]
    )
    _, receipt = _age(frame, np.ones(len(values)), plan)
    pos, neg = receipt["groups"][0]["legs"]
    assert pos["records"] == 12
    assert pos["factor"] == pytest.approx(2.0)
    assert pos["donor_level_before"] == pytest.approx(1000.0)
    assert neg["records"] == "3-9"
    assert neg["donor_level_before"] is None
    assert neg["weighted_carriers"] is None
    # An index factor does not reveal the donor, so the receipt keeps it.
    assert neg["factor"] == pytest.approx(1.1)

    small = pd.DataFrame({"a": [1000.0] * 5})
    plan = _plan([AgingGroup("a", ("a",), (AnchorLeg(LEG_POSITIVE, 2000.0),))])
    _, receipt = _age(small, np.ones(5), plan)
    leg = receipt["groups"][0]["legs"][0]
    assert leg["factor"] is None
    assert leg["donor_level_after"] is None


def test_aged_donor_is_stamped_and_refused_a_second_time():
    frame = pd.DataFrame({"a": [1.0, 2.0]})
    plan = _plan([AgingGroup("a", ("a",), (IndexLeg(LEG_POSITIVE, 2.0),))])
    aged, _ = _age(frame, np.ones(2), plan)
    assert aged.attrs[DONOR_AGING_ATTR] == "test-plan"
    assert DONOR_AGING_ATTR not in frame.attrs
    with pytest.raises(DonorAgingError, match="already aged"):
        _age(aged, np.ones(2), plan)


def _index(column: str, leg: str = LEG_SIGNED) -> AgingGroup:
    return AgingGroup(column, (column,), (IndexLeg(leg, 1.5),))


@pytest.mark.parametrize(
    ("frame", "plan", "columns", "message"),
    [
        (
            pd.DataFrame({"a": [1.0], "new": [1.0]}),
            _plan([_index("a")]),
            ["a", "new"],
            "undeclared \\['new'\\]",
        ),
        (
            pd.DataFrame({"a": [1.0], "b": [1.0]}),
            _plan([_index("a"), _index("b")]),
            ["a"],
            "declared but not an output \\['b'\\]",
        ),
        (
            pd.DataFrame({"a": [1.0]}),
            _plan([_index("a")], unaged={"a": "flag"}),
            ["a"],
            "more than once",
        ),
        (
            pd.DataFrame({"a": [1.0]}),
            _plan([_index("a"), _index("b")]),
            ["a", "b"],
            "lacks declared column",
        ),
        (
            pd.DataFrame({"a": [1.0, -1.0]}),
            _plan([_index("a", LEG_POSITIVE)]),
            ["a"],
            "leg it does not declare",
        ),
        (
            pd.DataFrame({"a": [1.0]}),
            _plan([AgingGroup("a", ("a",), (IndexLeg(LEG_SIGNED, 0.0),))]),
            ["a"],
            "finite and positive",
        ),
        (
            pd.DataFrame({"a": [-1.0]}),
            _plan(
                [
                    AgingGroup(
                        "a",
                        ("a",),
                        (AnchorLeg(LEG_POSITIVE, 5.0), IndexLeg(LEG_NEGATIVE, 1.0)),
                    )
                ]
            ),
            ["a"],
            "no donor carriers",
        ),
        (
            pd.DataFrame({"a": [1.0]}),
            _plan(
                [
                    AgingGroup(
                        "a",
                        ("a",),
                        (IndexLeg(LEG_SIGNED, 1.0), IndexLeg(LEG_POSITIVE, 1.0)),
                    )
                ]
            ),
            ["a"],
            "mixes a signed leg",
        ),
        (
            pd.DataFrame({"a": [1.0], "c": [1.0]}),
            _plan([], follows=[FollowRule("c", "a")], unaged={"a": "flag"}),
            ["a", "c"],
            "needs group members as bases",
        ),
        (
            pd.DataFrame({"a": [1.0], "b": [1.0], "c": [1.0]}),
            _plan(
                [_index("a"), _index("b")],
                follows=[ComponentFollowRule("c", (("b", "a"),))],
            ),
            ["a", "b", "c"],
            "not outputs",
        ),
        (
            pd.DataFrame({"a": [1.0], "c": [1.0]}),
            _plan(
                [_index("a")],
                follows=[RatioFollowRule("c", (RatioTerm(("a",), flag="missing"),))],
            ),
            ["a", "c"],
            "missing \\['missing'\\]",
        ),
        (
            pd.DataFrame({"a": [1.0], "b": [1.0], "c": [1.0]}),
            _plan(
                [_index("a"), _index("b")],
                follows=[RatioFollowRule("c", (RatioTerm(("a",), flag="b"),))],
            ),
            ["a", "b", "c"],
            "not outputs",
        ),
        (
            pd.DataFrame({"a": [0.0], "c": [-1.0]}),
            _plan([_index("a", LEG_POSITIVE)], follows=[FollowRule("c", "a")]),
            ["a", "c"],
            "declares no neg leg",
        ),
        (
            pd.DataFrame({"q": [1.0], "n": [1.0], "o": [1.0]}),
            _plan(
                [
                    AgingGroup(
                        "n",
                        ("n",),
                        (ResidualLeg(LEG_SIGNED, ("q", "n"), LEG_POSITIVE, 5.0),),
                    ),
                    AgingGroup(
                        "q",
                        ("q",),
                        (ResidualLeg(LEG_SIGNED, ("o", "q"), LEG_POSITIVE, 5.0),),
                    ),
                    _index("o"),
                ]
            ),
            ["q", "n", "o"],
            "aged by a group that is not residual",
        ),
    ],
)
def test_plans_and_donors_that_the_kernel_refuses(frame, plan, columns, message):
    with pytest.raises(DonorAgingError, match=message):
        age_donor(frame, weights=np.ones(len(frame)), plan=plan, columns=columns)


@settings(max_examples=150, deadline=None)
@given(_donor(("arm", "reference"), min_size=2))
def test_leg_scales_give_the_arm_the_reference_level(donor):
    frame, weights = donor
    arm = frame["arm"].to_numpy()
    reference = frame["reference"].to_numpy()
    scales = leg_level_scales(arm, weights, reference, weights)
    scaled = arm.copy()
    for leg, mask in ((LEG_POSITIVE, arm > 0), (LEG_NEGATIVE, arm < 0)):
        scaled[mask] = arm[mask] * scales[leg]["scale"]
    for leg in (LEG_POSITIVE, LEG_NEGATIVE):
        entry = scales[leg]
        reference_level, _, _ = weighted_leg_level(reference, weights, leg)
        scaled_level, _, _ = weighted_leg_level(scaled, weights, leg)
        if entry["status"] == "scaled":
            assert scaled_level == pytest.approx(reference_level, rel=1e-9)
        elif entry["status"] == "reference_lacks_leg":
            assert entry["scale"] == 0.0
            assert scaled_level is None
        else:
            assert entry["scale"] == 1.0
            assert entry["arm_level_before"] in (None, 0.0)


@pytest.mark.parametrize(
    ("count", "written"),
    [(0, "<3"), (2, "<3"), (3, "3-9"), (9, "3-9"), (10, 10), (12345, 12345)],
)
def test_record_counts_below_ten_are_banded(count, written):
    assert band_record_count(count) == written
