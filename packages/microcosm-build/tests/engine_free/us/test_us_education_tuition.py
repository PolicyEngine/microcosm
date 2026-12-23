"""Synthetic returns for the two education credits."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.spec_engine.imputation_semantics import (
    derive_primary_effective_predictor_tuples,
)
from microcosm.build.us_runtime.education_tuition import (
    AOTC_TOTAL,
    EDUCATION_TOTALS,
    LLC_TOTAL,
    TUITION,
    _receivers,
    _whole_students,
    disclosed_placement,
    disclosed_share_bound,
    place_education_tuition,
)
from microcosm.build.us_runtime.education_tuition import (
    US_AOTC_ELIGIBILITY_OUTPUT_COLUMNS as AOTC,
)
from microcosm.build.us_runtime.education_tuition import (
    US_LLC_ELIGIBILITY_OUTPUT_COLUMNS as LLC,
)
from microcosm.build.us_runtime.puf_qrf_chain import (
    PRIMARY_QRF_TARGET_ORDER,
    primary_qrf_checkpoint_spec,
)
from microcosm.build.us_runtime.puf_support import (
    PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
    PUF_TAX_DETAIL_PERSON_LEAVES,
    PUF_TAX_DETAIL_PERSON_OUTPUTS,
    puf_tax_detail_donor_level_pin_identity,
)
from microcosm.build.us_runtime.source_runtime import (
    _PUF_POLICYENGINE_VARIABLE_PARAMETER_KEYS,
)


def _units(credit, tuition=0, weight=1, income=30_000, joint=False, separate=False):
    return pd.DataFrame(
        {
            AOTC_TOTAL: credit,
            LLC_TOTAL: tuition,
            "weight": weight,
            "total_income": income,
            "joint": joint,
            "separate": separate,
        },
        index=np.arange(1, len(credit) + 1),
    )


def credit_by_unit(units):
    return units[AOTC_TOTAL]


def _people(units, students, ages=20, roles="HEAD"):
    return pd.DataFrame(
        {
            "person_id": np.arange(1, len(units) + 1),
            "person_tax_unit_id": units,
            "is_full_time_college_student": students,
            "age": ages,
            "tax_unit_role_input": roles,
        }
    )


def _credit(tuition):
    # Form 8863, before phaseout.
    return np.minimum(2_000, tuition) + 0.25 * np.clip(tuition - 2_000, 0, 2_000)


@pytest.mark.parametrize(
    "credit,one,two,unplaced",
    [
        (1_200, 1_200, [0, 1_200], 0),
        (2_000, 2_000, [0, 2_000], 0),
        (2_300, 3_200, [0, 3_200], 0),
        (2_500, 4_000, [0, 4_000], 0),
        (4_000, 4_000, [2_000, 2_000], 1_500),
        (5_000, 4_000, [4_000, 4_000], 2_500),
    ],
)
def test_credit_shares(credit, one, two, unplaced):
    for count, expected, lost in [(1, [one], unplaced), (2, two, 0)]:
        people = _people(
            [1] * count, True, [32, 19][:count], ["HEAD", "DEPENDENT"][:count]
        )
        placed, report = place_education_tuition(people, _units([credit]), seed=41)
        assert placed[TUITION].tolist() == expected
        for name in AOTC:
            assert placed[name].tolist() == [x > 0 for x in expected]
        assert not placed[list(LLC)].any().any()
        assert report["unplaced_aotc_credit"] == lost
        assert _credit(placed[TUITION]).sum() + lost == credit


def test_both_kinds_and_credit_formulas():
    people = _people(
        [1, 1, 1], [False, True, True], [53, 19, 24], ["HEAD", "DEPENDENT", "DEPENDENT"]
    )
    placed, _ = place_education_tuition(people, _units([2_300], 12_000), seed=5)
    assert placed[TUITION].tolist() == [0, 3_200, 12_000]
    for name in AOTC:
        assert placed[name].tolist() == [False, True, False]
    for name in LLC:
        assert placed[name].tolist() == [False, False, True]
    aotc = placed[list(AOTC)].all(axis=1)
    llc = placed[list(LLC)].all(axis=1) & ~aotc
    assert _credit(placed.loc[aotc, TUITION]).sum() == 2_300
    assert 0.20 * min(10_000, placed.loc[llc, TUITION].sum()) == 2_000


def test_lifetime_priority_and_unmatched():
    people = _people(
        [1, 2, 2, 3, 3, 4, 4],
        [True, True, False, False, False, False, True],
        roles=["HEAD", "HEAD", "SPOUSE", "SPOUSE", "HEAD", "HEAD", "DEPENDENT"],
    )
    placed, report = place_education_tuition(
        people, _units([2_500, 2_500, 0, 0], 3_000, weight=[4, 1, 1, 1]), seed=0
    )
    assert placed[TUITION].tolist() == [4_000, 4_000, 3_000, 0, 3_000, 0, 3_000]
    assert report["unplaced_llc_returns"] == 1
    assert report["unplaced_llc_weight"] == 4
    assert report["unplaced_llc_tuition"] == 12_000


def test_no_receivers_and_short_return():
    people = _people([1, 2, 3], [False, True, True])
    placed, report = place_education_tuition(
        people, _units([1_200, 4_000, 0], income=[12_000, 70_000, 70_000]), seed=13
    )
    assert placed[TUITION].tolist() == [0, 4_000, 1_500]
    assert report["unplaced_aotc_credit"] == 1_200
    assert report["aotc_moves"][0]["weight_difference"] == -1


@pytest.mark.parametrize("cut", [25_000, 50_000, 100_000, 200_000, 500_000])
def test_same_band_first_then_neighbor_then_other_filing_type(cut):
    people = _people([1, 2, 3, 4], [False, True, True, True])
    units = _units(
        [2_000, 0, 0, 0],
        income=[cut, cut, cut - 1, cut],
        joint=[True, False, True, True],
    )
    for length, expected in [(4, 4), (3, 3), (2, 2)]:
        placed, _ = place_education_tuition(
            people.iloc[:length], units.iloc[:length], seed=3
        )
        assert placed.loc[expected - 1, TUITION] == 2_000
        assert placed[TUITION].sum() == 2_000


def test_weighted_returns_and_dollars():
    units = _units([1_200, 2_300, 0, 0, 0, 0, 0], weight=[3, 5, 2, 2, 2, 2, 2])
    people = _people(units.index, [False, False, True, True, True, True, True])
    placed, report = place_education_tuition(people, units, seed=5)
    weights = units["weight"].to_numpy()
    assert weights @ (placed[TUITION] > 0) == pytest.approx(8, rel=0.01)
    assert weights @ _credit(placed[TUITION]) == pytest.approx(15_100, rel=0.01)
    assert report["unplaced_aotc_credit"] == 0
    assert report["aotc_moves"][0]["receiver_weight"] == 8


def test_stable_ids_break_ties_and_seed_selects_receivers():
    people = _people(
        [1, 1, 2, *range(3, 20)],
        [True, True, False, *([True] * 17)],
        roles=["HEAD", "DEPENDENT", *(["HEAD"] * 18)],
    )
    units = _units([2_300, 2_000, *([0] * 17)])
    placed, report = place_education_tuition(people, units, seed=2)
    assert placed[TUITION].tolist()[:2] == [3_200, 0]
    shuffled, again = place_education_tuition(
        people.iloc[::-1], units.iloc[::-1], seed=2
    )
    pd.testing.assert_frame_equal(placed, shuffled.sort_index())
    assert report == again
    assert any(
        not placed.equals(place_education_tuition(people, units, seed=i)[0])
        for i in range(3, 8)
    )


def test_hand_kept_schemas_and_effective_predictors():
    root = Path(__file__).resolve().parents[3] / "src/microcosm/build"
    schema = root / "spec_engine/schema"
    stages = json.loads((root / "us/source_stages.json").read_text())["stages"]
    operation = next(
        op
        for stage in stages
        for op in stage["operations"]
        if op["kind"] == "derive_puf_policyengine_variables"
    )
    assert set(operation) == {"kind", *_PUF_POLICYENGINE_VARIABLE_PARAMETER_KEYS}

    def blocks(node):
        if isinstance(node, dict):
            properties = node.get("properties", {})
            if (
                properties.get("kind", {}).get("const") == operation["kind"]
                or "leg_the_donor_lacks" in properties
            ):
                yield node
            for value in node.values():
                yield from blocks(value)
        if isinstance(node, list):
            for value in node:
                yield from blocks(value)

    matches = list(blocks(json.loads((schema / "sources.schema.json").read_text())))
    assert matches
    for block in matches:
        assert set(operation) == set(block["properties"]) == set(block["required"])
    imputation = json.loads((schema / "imputation.schema.json").read_text())
    pins = list(blocks(imputation))
    assert pins
    identity = puf_tax_detail_donor_level_pin_identity()
    for pin in pins:
        assert set(pin["required"]) == set(pin["properties"]) == set(identity)
    checkpoint = imputation["properties"]["primary_checkpoint"]
    assert (
        set(checkpoint["properties"])
        == set(checkpoint["required"])
        == set(primary_qrf_checkpoint_spec())
        == {"schema_version", "target_order_digest_rule", "draws_by_output"}
    )
    draws = checkpoint["properties"]["draws_by_output"]
    assert set(draws["required"]) == set(draws["properties"]) == {TUITION}
    assert draws["properties"][TUITION]["const"] == list(EDUCATION_TOTALS)
    assert set(EDUCATION_TOTALS).isdisjoint(PUF_TAX_DETAIL_PERSON_LEAVES)
    targets = [
        {"name": name, "entity": entity}
        for entity, names in [
            ("person", PUF_TAX_DETAIL_PERSON_OUTPUTS),
            ("tax_unit", PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS),
        ]
        for name in names
    ]
    result = derive_primary_effective_predictor_tuples(
        {
            "families": [
                {
                    "stage": "primary_puf_qrf",
                    "chaining": "base_plus_preceding_declared_targets",
                    "predictors": ["base"],
                    "targets": targets,
                }
            ],
            "primary_checkpoint": primary_qrf_checkpoint_spec(),
            "predictor_blocks": {"base": {"columns": ["age"]}},
        }
    )
    assert [row["target"] for row in result] == list(PRIMARY_QRF_TARGET_ORDER)
    after = next(row for row in result if row["target"] == "casualty_loss")
    assert after["predictors"][-2:] == list(EDUCATION_TOTALS)


def test_receiver_weight_can_require_widening_even_when_dollars_fit():
    people = _people([1, 2, 3, 4], [False, False, True, True])
    units = _units([1_000, 1_200, 0, 0], income=[30_000, 30_000, 30_000, 60_000])
    placed, report = place_education_tuition(people, units, seed=4)
    assert placed[TUITION].tolist() == [0, 0, 1_000, 1_200]
    assert report["aotc_moves"][0]["weight_difference"] == 0


def test_receivers_set_student_counts_before_spreading_credit():
    units = _units([2_500] * 3 + [0] * 3, weight=[10] * 3 + [9.9] * 3)
    people = _people([1, 2, 3, 4, 5, 5, 6, 6], [False] * 3 + [True] * 5)
    placed, receipt = place_education_tuition(people, units, seed=2)
    assert placed[TUITION].tolist() == [0, 0, 0, 4_000, 4_000, 0, 4_000, 0]
    (group,) = receipt["aotc_moves"]
    assert group["weighted_students_in"] == 30
    assert group["weighted_students_out"] == pytest.approx(29.7)
    assert group["unplaced_credit"] == pytest.approx(750)
    assert group["moved_credit"] + group["unplaced_credit"] == pytest.approx(75_000)


def test_light_receivers_do_not_turn_one_student_into_two():
    # Three returns of weight 30 can stand in for ten of weight 10. The last
    # ten returns' credit has nowhere to go.
    units = _units([2_500] * 10 + [0] * 4, weight=[10] * 10 + [30] * 4)
    people = _people(
        [*range(1, 11), *np.repeat(range(11, 15), 2)], [False] * 10 + [True] * 8
    )
    placed, receipt = place_education_tuition(people, units, seed=2)
    assert sorted(placed[TUITION]) == [0] * 15 + [4_000] * 3
    (group,) = receipt["aotc_moves"]
    assert group["weighted_students_in"] == 100
    assert group["weighted_students_out"] == 90
    assert group["unplaced_credit"] == pytest.approx(25_000)


@pytest.mark.parametrize("credit,students", [(2_500, 1), (2_501, 2)])
def test_a_credit_above_one_student_limit_needs_two(credit, students):
    people = _people([1, 2, 2], [False, True, True])
    placed, receipt = place_education_tuition(people, _units([credit, 0]), seed=2)
    assert (placed[TUITION] > 0).sum() == students
    assert receipt["unplaced_aotc_credit"] == pytest.approx(0)


def test_mixed_credits_keep_the_donors_total_of_students():
    # The donors hold 9 + 20 + 36 = 65 weighted students. Rounding each
    # return by itself gave these three returns 80.
    units = _units([2_500, 5_000, 7_500, 0, 0, 0], weight=[9, 10, 12, 10, 10, 10])
    people = _people([1, 2, 3, *np.repeat([4, 5, 6], 3)], [False] * 3 + [True] * 9)
    placed, receipt = place_education_tuition(people, units, seed=2)
    (group,) = receipt["aotc_moves"]
    assert group["weighted_students_in"] == 65
    assert group["weighted_students_out"] == 60
    assert sorted(
        (placed[TUITION] > 0).groupby(people["person_tax_unit_id"]).sum()
    ) == [
        0,
        0,
        0,
        1,
        2,
        3,
    ]
    assert group["moved_credit"] == 150_000
    assert group["unplaced_credit"] == 12_500


def test_a_receiver_shares_its_credit_among_the_students_chosen_for_it():
    # The donor holds ten weighted students, so the one receiver takes two.
    # Its $2,250 would fit one student, but that would leave six.
    units = _units([2_700, 0], weight=[5, 6])
    people = _people([1, 2, 2], [False, True, True])
    placed, receipt = place_education_tuition(people, units, seed=2)
    assert placed[TUITION].tolist() == [0, 1_125, 1_125]
    (group,) = receipt["aotc_moves"]
    assert group["weighted_students_in"] == 10
    assert group["weighted_students_out"] == 12
    assert group["moved_credit"] == pytest.approx(13_500)


def test_the_last_heavy_return_takes_one_student():
    units = _units([10_000, 0], weight=[1, 2.5])
    people = _people([1, 2, 2], [False, True, True])
    placed, receipt = place_education_tuition(people, units, seed=2)
    assert placed[TUITION].tolist() == [0, 4_000, 0]
    (group,) = receipt["aotc_moves"]
    assert group["weighted_students_out"] == 2.5
    assert group["moved_credit"] == 6_250
    assert receipt["unplaced_aotc_credit"] == 3_750


@pytest.mark.parametrize(
    "goal,weight,expected",
    [
        # Two and a half of the second are as near as three: round up.
        ([3.0], [1.2], [3]),
        # Three are a hair further away than two.
        ([3.0], [1.2000000001], [2]),
        # Donors that end where a receiver does add nothing to the next.
        ([2.0, 2.0, 4.0], [1.0, 1.0, 1.0], [2, 0, 2]),
        # A weight too small to change the running total.
        ([1.0, 1.0 + 1e-17, 2.0], [1.0, 1e-17, 1.0], [1, 0, 1]),
    ],
)
def test_whole_students_land_nearest_the_goal(goal, weight, expected):
    held = _whole_students(np.array(goal), np.array(weight), np.full(len(goal), 3.0))
    assert held.tolist() == expected


@pytest.mark.parametrize("seed", range(5))
def test_rounding_adds_half_of_one_return_at_most(seed):
    draw = np.random.default_rng(seed)
    weight = draw.uniform(1, 40, 120)
    credit = draw.choice([700, 2_500, 4_100, 7_500], 20)
    units = _units([*credit, *([0] * 100)], weight=weight)
    size = np.r_[np.ones(20, dtype=int), draw.integers(1, 4, 100)]
    people = _people(np.repeat(units.index, size), np.repeat(np.arange(120) > 19, size))
    placed, receipt = place_education_tuition(people, units, seed=seed)
    (group,) = receipt["aotc_moves"]
    extra = group["weighted_students_out"] - group["weighted_students_in"]
    holders = (placed[TUITION] > 0).groupby(people["person_tax_unit_id"]).sum()
    received = holders.index[(holders > 0) & (credit_by_unit(units) == 0)]
    assert extra <= units.loc[received, "weight"].max() / 2 + 1e-9
    assert group["weighted_students_out"] == pytest.approx(
        units["weight"] @ holders.reindex(units.index)
    )
    assert group["moved_credit"] + group["unplaced_credit"] == pytest.approx(
        group["displaced_credit"]
    )
    holds = (placed[TUITION] > 0).groupby(people["person_tax_unit_id"]).any()
    assert group["receiver_weight"] == pytest.approx(weight @ holds.to_numpy())


def _receipt(displaced, receivers, kept=0, weight=1.0, separate=0):
    """Place credits from several income bands and return the full receipt."""
    credit, income, students, separates, weights = [], [], [], [], []

    def add(count, amount, level, student, alone=False, size=1.0):
        credit.extend([amount] * count)
        income.extend([level] * count)
        students.extend([student] * count)
        separates.extend([alone] * count)
        weights.extend([size] * count)

    for level, (out, into) in enumerate(zip(displaced, receivers, strict=True)):
        cut = 10_000 + 25_000 * level
        add(out, 2_500, cut, False, size=weight)
        add(into, 0, cut, True)
    add(kept, 2_500, 600_000, True)
    add(separate, 0, 600_000, False, alone=True)
    units = _units(
        credit,
        tuition=[900 if x else 0 for x in separates],
        weight=weights,
        income=income,
        separate=separates,
    )
    return place_education_tuition(_people(units.index, students), units, seed=2)[1]


_SHOWN = {
    "displaced_returns",
    "receiving_returns",
    "displaced_weight",
    "receiver_weight",
    "student_ratio",
}


def test_receipt_shows_groups_and_total_when_every_group_has_ten_returns():
    full = _receipt([10, 12], [10, 12], kept=10, separate=10)
    shown = disclosed_placement(full)
    assert [row["displaced_returns"] for row in shown["aotc_moves"]] == [10, 12]
    assert not shown["aotc_moves_withheld"]
    assert shown["aotc_moves_total"]["displaced_returns"] == 22
    assert not shown["separate_llc_withheld"] and shown["separate_llc_returns"] == 10


def test_receipt_names_only_counts_weights_and_a_student_ratio():
    # An amount beside the finished file could give one return away.
    shown = disclosed_placement(_receipt([10, 12], [10, 12], kept=10, separate=10))
    assert set(shown) == {
        "aotc_moves",
        "aotc_moves_withheld",
        "aotc_moves_total",
        "aotc_moves_total_withheld",
        *(
            f"{kind}_llc_{name}"
            for kind in ("separate", "unplaced")
            for name in ("returns", "weight", "withheld")
        ),
    }
    assert set(shown["aotc_moves_total"]) == _SHOWN
    for row in shown["aotc_moves"]:
        assert set(row) == {"income_band", "joint", *_SHOWN}
    json.dumps(shown, allow_nan=False)


def test_one_small_group_hides_every_group_but_not_the_total():
    # Ten returns in one band and one in another. Showing the ten beside the
    # total would give away the one by subtraction.
    full = _receipt([10, 1], [10, 1])
    assert [row["displaced_returns"] for row in full["aotc_moves"]] == [10, 1]
    shown = disclosed_placement(full)
    assert shown["aotc_moves_withheld"] and shown["aotc_moves"] is None
    assert shown["aotc_moves_total"]["displaced_returns"] == 11


@pytest.mark.parametrize(
    "displaced,receivers,ratio",
    [
        (99, 99, None),
        (100, 100, 1.0),
        # One return's credit found no place, then six, then most of them.
        (200, 199, 0.99),
        (100, 94, 0.94),
        (100, 40, 0.4),
    ],
)
def test_student_ratio_needs_a_hundred_returns(displaced, receivers, ratio):
    total = disclosed_placement(_receipt([displaced], [receivers]))["aotc_moves_total"]
    assert total["displaced_returns"] == displaced
    assert total["student_ratio"] == ratio


@pytest.mark.parametrize("small,large", [(2_501, 2_502), (2_501, 5_000)])
def test_receipt_does_not_change_with_one_credit(small, large):
    # The finished file shows what 19 receivers of weight one hold. A share of
    # the credit placed would then bound the 100 donors' total to one amount.
    def shown(credit):
        units = _units(
            [credit, *([1] * 99), *([0] * 19)],
            weight=[500] * 100 + [1] * 19,
            income=[30_000] * 119,
        )
        people = _people(units.index, [True] + [False] * 99 + [True] * 19)
        _, receipt = place_education_tuition(people, units, seed=2)
        return receipt["aotc_moves"], disclosed_placement(receipt)

    (low, shown_low), (high, shown_high) = map(shown, (small, large))
    assert low != high
    assert shown_low == shown_high
    assert shown_low["aotc_moves_total"]["displaced_returns"] == 100


def test_nothing_displaced_leaves_no_ratio():
    shown = disclosed_placement(_receipt([0], [10]))
    assert shown["aotc_moves"] == []
    assert shown["aotc_moves_total"]["displaced_returns"] == 0
    assert shown["aotc_moves_total"]["student_ratio"] is None


@pytest.mark.parametrize("clipped", [0, 9, 10, 10_000])
def test_share_bound_record_leaves_out_every_amount(clipped):
    record = {
        "output": AOTC_TOTAL,
        "clipped_row_count": clipped,
        "clipped_mass_before": 5.0,
        "clipped_mass_after": 4.0,
        "largest_weighted_draw_before": 1_700.0,
        "largest_weighted_draw_after": 1_700.0,
        "recipient_count": 40,
    }
    assert disclosed_share_bound(record) == {
        "output": AOTC_TOTAL,
        "clipped_row_count": clipped,
        "clipped_mass_before": None,
        "clipped_mass_after": None,
        "largest_weighted_draw_before": None,
        "largest_weighted_draw_after": None,
        "recipient_count": 40,
    }


@pytest.mark.parametrize(
    "displaced,receivers,weight",
    [([9], [10], 1.0), ([4, 5], [9, 9], 1.0), ([10], [5], 0.5)],
)
def test_a_small_total_is_withheld_too(displaced, receivers, weight):
    shown = disclosed_placement(
        _receipt(displaced, receivers, weight=weight, separate=9)
    )
    assert shown["aotc_moves"] is None and shown["aotc_moves_total"] is None
    assert shown["aotc_moves_withheld"] and shown["aotc_moves_total_withheld"]
    assert shown["separate_llc_withheld"] and shown["separate_llc_returns"] is None
    assert shown["separate_llc_weight"] is None
    assert not shown["unplaced_llc_withheld"] and shown["unplaced_llc_returns"] == 0


def test_returns_without_weight_do_not_count_toward_the_floor():
    units = _units(
        [2_500] * 10 + [0] * 10,
        tuition=[900] * 10 + [0] * 10,
        weight=[1] * 9 + [0] + [1] * 10,
    )
    full = place_education_tuition(
        _people(units.index, [False] * 10 + [True] * 10), units, seed=2
    )[1]
    assert full["aotc_moves"][0]["displaced_returns"] == 9
    assert disclosed_placement(full)["aotc_moves_total"] is None


def test_swap_must_fit_the_weight_budget():
    # The heavy return holds two students, but its weight is five times the
    # budget.
    chosen = _receivers(
        np.arange(3),
        np.array([1.0, 1.0, 10.0]),
        2_500 * np.array([1, 1, 2]),
        count=2,
        dollars=7_500,
    )
    assert chosen.tolist() == [0, 1]


def test_a_later_return_takes_the_students_an_earlier_one_cannot_hold():
    # The donors hold three weighted students. The heavier return has one
    # student only, so the lighter one stands in for the rest.
    units = _units([2_500, 5_000, 0, 0], weight=[1, 1, 1.5, 0.5])
    people = _people([1, 2, 3, 4, 4, 4], [False, False, True, True, True, True])
    placed, receipt = place_education_tuition(people, units, seed=2)
    assert placed[TUITION].tolist() == [0, 0, 4_000, 4_000, 4_000, 4_000]
    (group,) = receipt["aotc_moves"]
    assert group["weighted_students_in"] == group["weighted_students_out"] == 3
    assert receipt["unplaced_aotc_credit"] == 0


@pytest.mark.parametrize("next_weight", [1, 4])
def test_heavy_receiver_waits_for_nearer_weight_in_next_band(next_weight):
    units = _units(
        [2_500, 0, 0], weight=[1, 100, next_weight], income=[20_000, 20_000, 30_000]
    )
    people = _people([1, 2, 3], [False, True, True])
    placed, receipt = place_education_tuition(people, units, seed=13)
    assert placed.loc[1, TUITION] == 0
    assert _credit(placed.loc[2, TUITION]) * next_weight == 2_500
    assert receipt["aotc_moves"][0]["receiver_weight"] == next_weight


def test_separate_returns_cannot_keep_or_receive_a_credit():
    units = _units(
        [2_500, 0, 0],
        tuition=[7_000, 800, 0],
        weight=3,
        separate=[True, True, False],
        income=[10_000, 10_000, 30_000],
    )
    placed, receipt = place_education_tuition(_people(units.index, True), units, seed=4)
    assert placed[TUITION].tolist() == [7_000, 800, 4_000]
    assert placed[list(AOTC)].all(axis=1).tolist() == [False, False, True]
    assert placed[list(LLC)].all(axis=1).tolist() == [True, True, False]
    assert receipt["separate_llc_returns"] == 2
    assert receipt["separate_llc_weight"] == 6
    assert receipt["separate_llc_tuition"] == 23_400
    assert receipt["unplaced_llc_tuition"] == 0


def test_only_one_capacity_swap_when_the_gap_is_small():
    chosen = _receivers(
        np.arange(6),
        np.ones(6),
        2_500 * np.array([1, 1, 1, 2, 2, 2]),
        count=3,
        dollars=7_501,
    )
    assert len(chosen) == 3
    assert sum(chosen < 3) == 2
    assert chosen[chosen < 3].tolist() == sorted(chosen[chosen < 3])
