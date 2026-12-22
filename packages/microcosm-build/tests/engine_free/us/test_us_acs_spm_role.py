"""The ACS arm of the SPM independence role (``with_acs_spm_independence_role``).

Examples and refusals. The for-all-inputs invariants (the RELSHIPP rule under
any row order, age blindness, which units lack a classified adult, and the
differential against the loader's CPS relationship encoding) are in
``test_us_acs_spm_role_properties.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import acs_inputs, acs_local_spm_units
from microcosm.build.us_runtime.acs_inputs import (
    ACS_SPM_ROLE_PARTITION,
    ACS_SPM_ROLE_RULE,
    ACS_SPM_ROLE_SPLIT_PARTITION,
    ACS_SPM_ROLE_SPLIT_RULE,
    map_acs_native_inputs,
    with_acs_spm_independence_role,
)
from microcosm.build.us_runtime.spm_composition import check_spm_composition
from microcosm.build.us_runtime.spm_role_source import (
    NATIVE_SPM_ROLE,
    SPM_ADULT_RULE,
    SPM_ROLE_RULE,
)
from microcosm.frame import Frame
from test_support.microcosm_build.us_acs_spm_role import (
    acs_frame,
    role_by_person,
    split_spm_units,
)

#: The household partition's receipt, key by key and in order, as it was
#: before the split partition existed (the pool lane's pins read it).
_HOUSEHOLD_RECEIPT_KEYS = [
    "column",
    "entity",
    "source_columns",
    "rule",
    "partition",
    "asec_rule",
    "adult_rule",
    "provenance",
    "persons",
    "spm_units",
    "role_true_persons",
    "role_branches",
    "persons_aged_15_to_17",
    "independent_minor_persons",
    "housing_units_classified_only_by_role",
    "group_quarters_units_without_classified_adult",
    "weighted_role_share",
    "weighted_minor_role_share",
]

# ---------------------------------------------------------------------------
# The rule, by relationship code
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "household,target,expected",
    [
        ([(20, 40)], 0, True),
        ([(20, 40), (21, 38)], 1, True),
        ([(20, 40), (23, 38)], 1, True),
        # An unmarried partner is not a family member (ASEC A_FAMREL 0).
        ([(20, 40), (22, 38)], 1, False),
        ([(20, 40), (24, 38)], 1, False),
        *[([(20, 40), (code, 30)], 1, False) for code in range(25, 37)],
        # A group-quarters record is one person, the head of its own unit.
        ([(37, 40)], 0, True),
        ([(38, 19)], 0, True),
    ],
)
def test_role_follows_relshipp(household, target, expected) -> None:
    frame = acs_frame([household])

    role = with_acs_spm_independence_role(frame).frame.table("person")[NATIVE_SPM_ROLE]

    assert role.dtype == np.dtype(bool)
    assert bool(role.iloc[target]) is expected


def test_role_ignores_age_so_a_minor_head_classifies_the_unit() -> None:
    # Two households whose only candidate adult is a 16-year-old reference
    # person (117 such ACS 2024 housing units) and a married 17-year-old.
    frame = acs_frame([[(20, 16), (28, 12)], [(20, 17), (21, 17), (25, 1)]])

    result = with_acs_spm_independence_role(frame)

    assert role_by_person(result.frame).tolist() == [True, False, True, True, False]
    assert check_spm_composition(result.frame).status == "PASS"
    assert result.provenance["housing_units_classified_only_by_role"] == 2
    assert result.provenance["independent_minor_persons"] == 3


def test_receipt_records_rule_branches_and_shares() -> None:
    frame = acs_frame(
        [
            [(20, 45), (21, 44), (25, 16), (25, 12)],
            [(20, 70)],
            [(37, 16)],
            [(38, 12)],
        ],
        typehugq=[1, 1, 2, 3],
    )

    result = with_acs_spm_independence_role(frame)

    weights = np.repeat([10.0, 20.0, 30.0, 40.0], [4, 1, 1, 1])
    role = np.asarray([1, 1, 0, 0, 1, 1, 1], dtype=bool)
    minor = np.asarray([0, 0, 1, 0, 0, 1, 0], dtype=bool)
    assert result.provenance == {
        "column": NATIVE_SPM_ROLE,
        "entity": "person",
        "source_columns": ["RELSHIPP"],
        "rule": ACS_SPM_ROLE_RULE,
        "partition": ACS_SPM_ROLE_PARTITION,
        "asec_rule": SPM_ROLE_RULE,
        "adult_rule": SPM_ADULT_RULE,
        "provenance": "acs_2024_1yr_native",
        "persons": 7,
        "spm_units": 4,
        "role_true_persons": 5,
        "role_branches": {
            "reference_person": 2,
            "spouse_of_reference_person": 1,
            "group_quarters_sole_person": 2,
        },
        "persons_aged_15_to_17": 2,
        "independent_minor_persons": 1,
        "housing_units_classified_only_by_role": 0,
        "group_quarters_units_without_classified_adult": 1,
        "weighted_role_share": pytest.approx(weights[role].sum() / weights.sum()),
        "weighted_minor_role_share": pytest.approx(
            weights[role & minor].sum() / weights[minor].sum()
        ),
    }
    assert list(result.provenance) == _HOUSEHOLD_RECEIPT_KEYS
    assert list(result.provenance["role_branches"]) == [
        "reference_person",
        "spouse_of_reference_person",
        "group_quarters_sole_person",
    ]


def test_group_quarters_child_is_counted_not_refused() -> None:
    """Intended gap: a GQ child is a one-person unit with no classified adult.

    No role can classify an under-15 as an adult; the source declares group
    quarters outside the ACS SPM universe (``spm_universe_source``), so the
    derivation counts the unit instead of refusing the spine.
    """

    result = with_acs_spm_independence_role(acs_frame([[(20, 40)], [(37, 12)]]))

    assert role_by_person(result.frame).tolist() == [True, True]
    assert result.provenance["group_quarters_units_without_classified_adult"] == 1
    composition = check_spm_composition(result.frame)
    assert composition.status == "FAIL"
    assert composition.details["n_units_without_classified_adult"] == 1


def test_input_frame_is_not_mutated() -> None:
    frame = acs_frame([[(20, 40), (25, 10)]])
    before = frame.table("person").copy()

    with_acs_spm_independence_role(frame)

    pd.testing.assert_frame_equal(frame.table("person"), before)
    assert NATIVE_SPM_ROLE not in frame.table("person")


def test_the_shared_native_mapping_never_emits_therole_by_person() -> None:
    """The stacked pool maps ACS through ``map_acs_native_inputs`` too.

    Its ASEC arm carries no role and its ACS-row rule is an open decision
    (docs/us-spm-role-stage.md §7 Q1), so the role stays out of the shared
    mapping and its operator-boundary receipt.
    """

    frame = acs_frame([[(20, 40), (21, 39)]])
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"]["AGEP"] = tables["person"].pop("age")
    raw = Frame(tables, frame.schema, {"household": frame.weights_for("household")})

    mapped = map_acs_native_inputs(raw)

    assert NATIVE_SPM_ROLE not in mapped.frame.table("person")
    assert NATIVE_SPM_ROLE not in mapped.native_inputs


# ---------------------------------------------------------------------------
# The split partition (microcosm#1023): each split-off person heads a unit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("code", [34, 36])
def test_a_split_off_adult_heads_their_own_unit(code: int) -> None:
    households = [[(20, 40), (25, 10), (code, 30)]]
    frame = acs_frame(households, spm_units=split_spm_units(households, {(0, 2)}))

    result = with_acs_spm_independence_role(frame)

    # The reference unit keeps the household rule; the mover heads their own.
    assert role_by_person(result.frame).tolist() == [True, False, True]
    assert check_spm_composition(result.frame).status == "PASS"
    receipt = result.provenance
    assert receipt["partition"] == ACS_SPM_ROLE_SPLIT_PARTITION
    assert receipt["rule"] == ACS_SPM_ROLE_SPLIT_RULE
    assert receipt["spm_units"] == 2
    assert receipt["role_branches"] == {
        "reference_person": 1,
        "spouse_of_reference_person": 0,
        "group_quarters_sole_person": 0,
        "split_off_sole_person": 1,
    }
    assert receipt["split_off_spm_units"] == 1
    assert receipt["split_off_persons_aged_15_to_17"] == 0
    assert receipt["independent_minor_persons"] == 0


@pytest.mark.parametrize("code", [34, 36])
@pytest.mark.parametrize("age", [15, 16, 17])
def test_a_split_off_15_to_17_year_old_is_an_independent_minor(
    code: int, age: int
) -> None:
    """Option 1 (microcosm#1061): a split-off teen heads their own unit, so
    holds the role and is that unit's classified adult."""

    households = [[(20, 40), (code, age)]]
    frame = acs_frame(households, spm_units=split_spm_units(households, {(0, 1)}))

    result = with_acs_spm_independence_role(frame)

    assert role_by_person(result.frame).tolist() == [True, True]
    composition = check_spm_composition(result.frame)
    assert composition.status == "PASS"
    assert composition.details["n_units_without_classified_adult"] == 0
    assert result.provenance["split_off_persons_aged_15_to_17"] == 1
    assert result.provenance["independent_minor_persons"] == 1
    # The teen's unit has no member 18 or over: the role alone classifies it.
    assert result.provenance["housing_units_classified_only_by_role"] == 1


def test_split_receipt_names_the_partition_and_counts_the_split_off_heads() -> None:
    households = [
        [(20, 45), (21, 44), (25, 12), (34, 30), (36, 16)],
        [(20, 70)],
        [(37, 16)],
    ]
    frame = acs_frame(
        households,
        typehugq=[1, 1, 2],
        spm_units=split_spm_units(households, {(0, 3), (0, 4)}),
    )

    result = with_acs_spm_independence_role(frame)

    weights = np.repeat([10.0, 20.0, 30.0], [5, 1, 1])
    role = np.asarray([1, 1, 0, 1, 1, 1, 1], dtype=bool)
    minor = np.asarray([0, 0, 0, 0, 1, 0, 1], dtype=bool)
    assert role_by_person(result.frame).tolist() == role.tolist()
    assert result.provenance == {
        "column": NATIVE_SPM_ROLE,
        "entity": "person",
        "source_columns": ["RELSHIPP"],
        "rule": ACS_SPM_ROLE_SPLIT_RULE,
        "partition": ACS_SPM_ROLE_SPLIT_PARTITION,
        "asec_rule": SPM_ROLE_RULE,
        "adult_rule": SPM_ADULT_RULE,
        "provenance": "acs_2024_1yr_native",
        "persons": 7,
        "spm_units": 5,
        "role_true_persons": 6,
        "role_branches": {
            "reference_person": 2,
            "spouse_of_reference_person": 1,
            "group_quarters_sole_person": 1,
            "split_off_sole_person": 2,
        },
        "split_off_spm_units": 2,
        "split_off_persons_aged_15_to_17": 1,
        "persons_aged_15_to_17": 2,
        "independent_minor_persons": 2,
        "housing_units_classified_only_by_role": 1,
        "group_quarters_units_without_classified_adult": 0,
        "weighted_role_share": pytest.approx(weights[role].sum() / weights.sum()),
        "weighted_minor_role_share": pytest.approx(
            weights[role & minor].sum() / weights[minor].sum()
        ),
    }
    # The split's two counts follow the role branches; every household key
    # keeps its place.
    keys = list(result.provenance)
    assert keys[: keys.index("role_branches") + 1] == _HOUSEHOLD_RECEIPT_KEYS[:12]
    assert keys[12:14] == ["split_off_spm_units", "split_off_persons_aged_15_to_17"]
    assert keys[14:] == _HOUSEHOLD_RECEIPT_KEYS[12:]


def test_a_nonrelative_left_in_the_reference_unit_holds_no_role() -> None:
    households = [[(20, 40), (34, 30), (36, 52), (22, 38)]]
    frame = acs_frame(households, spm_units=split_spm_units(households, {(0, 1)}))

    result = with_acs_spm_independence_role(frame)

    assert role_by_person(result.frame).tolist() == [True, True, False, False]
    assert result.provenance["split_off_spm_units"] == 1


def test_the_role_holds_the_splits_own_codes_and_minimum_age() -> None:
    """``acs_inputs`` keeps its own copy, so the stacked pool, which maps ACS
    rows through it, reaches no split code; the copy must stay the split's."""

    assert (
        acs_inputs._ACS_SPLIT_OFF_RELATIONSHIPS
        == acs_local_spm_units.ACS_ADULT_NONRELATIVE_RELATIONSHIPS
    )
    assert (
        acs_inputs._ACS_SPLIT_OFF_MIN_AGE
        == acs_local_spm_units.ACS_ADULT_NONRELATIVE_MIN_AGE
    )
    assert acs_inputs._ACS_SPLIT_ISSUE == acs_local_spm_units.ACS_LOCAL_SPM_UNIT_ISSUE


def test_the_role_reads_the_split_structure_not_the_split_rule() -> None:
    """The split keeps a 36 who is a generation from an unmarried partner
    (microcosm#1061 review, C2). The role checks structure only, so a frame
    that splits one off anyway still gets the role; the split's own gate
    (``acs_local_spm_unit_signal_gate``) holds its rule."""

    households = [[(20, 40), (22, 25), (36, 50)]]
    frame = acs_frame(households, spm_units=split_spm_units(households, {(0, 2)}))

    result = with_acs_spm_independence_role(frame)

    assert role_by_person(result.frame).tolist() == [True, False, True]


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def _with_person_column(frame: Frame, column: str, values) -> Frame:
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"][column] = values
    return Frame(tables, frame.schema, {"household": frame.weights_for("household")})


def _without_person_column(frame: Frame, column: str) -> Frame:
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"] = tables["person"].drop(columns=[column])
    return Frame(tables, frame.schema, {"household": frame.weights_for("household")})


def test_refuses_to_overwrite_an_existingrole_by_person() -> None:
    frame = _with_person_column(acs_frame([[(20, 40)]]), NATIVE_SPM_ROLE, [True])

    with pytest.raises(ValueError, match="refuses to overwrite"):
        with_acs_spm_independence_role(frame)


@pytest.mark.parametrize("column", ["RELSHIPP", "age"])
def test_refuses_a_missing_required_column(column: str) -> None:
    frame = _without_person_column(acs_frame([[(20, 40)]]), column)

    with pytest.raises(ValueError, match=f"requires person column.*{column}"):
        with_acs_spm_independence_role(frame)


@pytest.mark.parametrize("value", [np.nan, 19, 39, 20.5])
def test_refuses_blank_or_off_domain_relshipp(value: float) -> None:
    frame = _with_person_column(
        acs_frame([[(20, 40), (25, 5)]]), "RELSHIPP", [20, value]
    )

    with pytest.raises(ValueError, match="blank or off-domain"):
        with_acs_spm_independence_role(frame)


def test_refuses_an_unobserved_age() -> None:
    frame = _with_person_column(acs_frame([[(20, 40)]]), "age", [np.nan])

    with pytest.raises(ValueError, match="observed age"):
        with_acs_spm_independence_role(frame)


def test_refuses_an_spm_unit_that_spans_households() -> None:
    frame = acs_frame([[(20, 40)], [(20, 50)]], spm_units=[1, 1])

    with pytest.raises(ValueError, match="only on the household SPM partition"):
        with_acs_spm_independence_role(frame)


@pytest.mark.parametrize(
    "household,spm_units,problem",
    [
        # Two split-off people share a unit.
        (
            [(20, 40), (34, 30), (36, 25)],
            [1, 2, 2],
            "split-off SPM unit of more than one person",
        ),
        # A split-off nonrelative under 15.
        ([(20, 40), (34, 14)], [1, 2], "split-off SPM unit whose person is under 15"),
        ([(20, 40), (36, 3)], [1, 2], "split-off SPM unit whose person is under 15"),
        # A relative, the spouse, an unmarried partner or a foster child.
        *[
            ([(20, 40), (code, 20)], [1, 2], "not an ACS roommate or other nonrelative")
            for code in (21, 22, 25, 35)
        ],
        # Several units, but no reference person's unit, or two.
        (
            [(34, 30), (36, 40)],
            [1, 2],
            "other than exactly one unit holds its RELSHIPP=20 reference person",
        ),
        (
            [(20, 40), (20, 41)],
            [1, 2],
            "other than exactly one unit holds its RELSHIPP=20 reference person",
        ),
        # Two group-quarters persons of one record, each alone.
        (
            [(37, 40), (38, 41)],
            [1, 2],
            "other than exactly one unit holds its RELSHIPP=20 reference person",
        ),
    ],
)
def test_refuses_a_split_that_is_not_the_adult_nonrelative_split(
    household, spm_units, problem
) -> None:
    frame = acs_frame([[(20, 60)], household], spm_units=[3, *spm_units])

    with pytest.raises(ValueError, match=problem):
        with_acs_spm_independence_role(frame)


@pytest.mark.parametrize(
    "household,problem",
    [
        ([(25, 10)], "not exactly one head"),
        ([(20, 40), (20, 41)], "not exactly one head"),
        ([(37, 40), (38, 41)], "not exactly one head"),
        ([(20, 40), (37, 41)], "not exactly one head"),
        ([(20, 40), (21, 40), (23, 40)], "more than one RELSHIPP 21/23 spouse"),
        ([(37, 40), (25, 10)], "group-quarters person shares the unit"),
        ([(20, 14)], "no classified adult"),
        ([(20, 14), (25, 3)], "no classified adult"),
    ],
)
def test_refuses_a_unit_that_breaks_the_household_structure(household, problem) -> None:
    with pytest.raises(ValueError, match=problem):
        with_acs_spm_independence_role(acs_frame([[(20, 40)], household]))


@pytest.mark.parametrize(
    "household,typehugq,match",
    [
        ([(20, 40)], 3, "disagree about group quarters"),
        ([(37, 40)], 1, "disagree about group quarters"),
        ([(20, 40)], 4, r"TYPEHUGQ in \{1, 2, 3\}"),
        ([(20, 40)], np.nan, r"TYPEHUGQ in \{1, 2, 3\}"),
    ],
)
def test_refuses_typehugq_that_contradicts_relshipp(household, typehugq, match) -> None:
    frame = acs_frame([[(20, 40)], household], typehugq=[1, typehugq])

    with pytest.raises(ValueError, match=match):
        with_acs_spm_independence_role(frame)
