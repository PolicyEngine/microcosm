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
    disclosed_placement,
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


@pytest.mark.parametrize("credit,students,lost", [(2_549, 1, 49), (2_551, 2, 0)])
def test_two_percent_line_between_one_and_two_students(credit, students, lost):
    people = _people([1, 2, 2], [False, True, True])
    placed, receipt = place_education_tuition(people, _units([credit, 0]), seed=2)
    assert (placed[TUITION] > 0).sum() == students
    assert receipt["unplaced_aotc_credit"] == pytest.approx(lost)


def test_receipt_withholds_figures_from_fewer_than_ten_returns():
    def place(count, receivers, weight):
        units = _units(
            [2_500] * count + [0] * receivers + [0] * count,
            tuition=[0] * (count + receivers) + [900] * count,
            weight=[weight] * count + [1] * receivers + [1] * count,
            separate=[False] * (count + receivers) + [True] * count,
        )
        students = [False] * count + [True] * receivers + [False] * count
        return place_education_tuition(_people(units.index, students), units, seed=2)

    _, full = place(10, 10, 1)
    shown = disclosed_placement(full)
    assert not shown["separate_llc_withheld"] and shown["separate_llc_returns"] == 10
    assert shown["aotc_moves"] == [{**full["aotc_moves"][0], "withheld": False}]
    assert shown["unplaced_aotc_credit"] == full["unplaced_aotc_credit"]
    for count, receivers, weight in ((9, 10, 1), (10, 5, 0.5)):
        _, full = place(count, receivers, weight)
        shown = disclosed_placement(full)
        (row,) = shown["aotc_moves"]
        assert row.pop("withheld") and row.pop("income_band") == 1
        assert row.pop("joint") is False and set(row.values()) == {None}
        assert shown["separate_llc_withheld"] == (count < 10)
        assert (shown["separate_llc_tuition"] is None) == (count < 10)
        assert (shown["unplaced_aotc_credit"] is None) == (count < 10)
        assert not shown["unplaced_llc_withheld"]
        assert shown["unplaced_llc_returns"] == 0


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


def test_spare_dollars_cannot_add_a_student_to_another_share():
    units = _units([2_500, 5_000, 0, 0], weight=[1, 1, 1.5, 0.5])
    people = _people([1, 2, 3, 4, 4, 4], [False, False, True, True, True, True])
    placed, receipt = place_education_tuition(people, units, seed=2)
    assert placed[TUITION].tolist() == [0, 0, 4_000, 4_000, 4_000, 0]
    assert receipt["unplaced_aotc_credit"] == 1_250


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
