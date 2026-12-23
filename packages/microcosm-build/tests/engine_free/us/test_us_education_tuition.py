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
)
from microcosm.build.us_runtime.source_runtime import (
    _PUF_POLICYENGINE_VARIABLE_PARAMETER_KEYS,
)


def _units(credit, tuition=0, weight=1, income=30_000, joint=False):
    return pd.DataFrame(
        {
            AOTC_TOTAL: credit,
            LLC_TOTAL: tuition,
            "weight": weight,
            "total_income": income,
            "joint": joint,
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
            if (
                node.get("properties", {}).get("kind", {}).get("const")
                == operation["kind"]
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
    checkpoint = json.loads((schema / "imputation.schema.json").read_text())[
        "properties"
    ]["primary_checkpoint"]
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
