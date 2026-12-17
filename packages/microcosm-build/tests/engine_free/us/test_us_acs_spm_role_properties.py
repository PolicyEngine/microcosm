"""Properties of the ACS SPM independence role over generated ACS spines.

Each test draws valid ACS households (housing units with exactly one
RELSHIPP=20 reference person, at most one spouse and any other members, or
one-person group-quarters records) and checks, for every such input:

- the rule: the role is a complete numpy Boolean equal to the RELSHIPP rule,
  whatever the row order;
- age blindness: changing any age (keeping heads and spouses 15 or older)
  never changes the role;
- composition: only group-quarters persons under 15 are left without a
  classified adult, and the independent composition checker agrees;
- differential: the role equals the loader's own CPS relationship encoding
  (``A_EXPRRP`` 1-4, or a group-quarters record's sole person), the analog the
  ASEC validation compared against the Census SPM fields;
- the split partition (microcosm#1023): with any of those housing units'
  roommates and other nonrelatives aged 15 or over split off alone, each
  split-off person holds the role and the reference unit keeps the household
  rule, under any row order and any ages.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from microcosm.build.us_runtime import acs_pums  # noqa: E402
from microcosm.build.us_runtime.acs_inputs import (  # noqa: E402
    with_acs_spm_independence_role,
)
from microcosm.build.us_runtime.spm_composition import (  # noqa: E402
    check_spm_composition,
)
from microcosm.build.us_runtime.spm_role_source import NATIVE_SPM_ROLE  # noqa: E402
from test_support.microcosm_build.us_acs_spm_role import (  # noqa: E402
    OTHER_MEMBER_CODES,
    ROLE_CODES,
    acs_frame,
    role_by_person,
    split_spm_units,
)


@st.composite
def _households(draw) -> list[list[tuple[int, float]]]:
    """Valid ACS households: housing units with one head, or one-person GQ."""

    households = []
    for _ in range(draw(st.integers(min_value=1, max_value=8))):
        if draw(st.booleans()) and draw(st.booleans()):
            code = draw(st.sampled_from((37, 38)))
            households.append([(code, draw(st.integers(0, 99)))])
            continue
        members = [(20, draw(st.integers(15, 99)))]
        if draw(st.booleans()):
            members.append((draw(st.sampled_from((21, 23))), draw(st.integers(15, 99))))
        members.extend(
            draw(
                st.lists(
                    st.tuples(st.sampled_from(OTHER_MEMBER_CODES), st.integers(0, 99)),
                    max_size=5,
                )
            )
        )
        households.append(members)
    return households


def _person_count(households) -> int:
    return sum(len(members) for members in households)


@st.composite
def _split_households(draw) -> tuple[list[list[tuple[int, float]]], set]:
    """Valid split partitions: any housing-unit member coded 34 or 36 and
    aged 15 or over may leave for a unit of their own (microcosm#1023)."""

    households = draw(_households())
    movers = {
        (index, member)
        for index, members in enumerate(households)
        for member, (code, age) in enumerate(members)
        if code in (34, 36) and age >= 15 and draw(st.booleans())
    }
    return households, movers


def _person_ids(households, movers) -> list[int]:
    """``acs_frame``'s person ids (1 up, in household order) of ``movers``."""

    starts = np.cumsum([0, *(len(members) for members in households)])
    return [int(starts[index]) + member + 1 for index, member in sorted(movers)]


def _split_frame(households, movers, *, order=None):
    typehugq = [
        2 if members[0][0] == 37 else 3 if members[0][0] == 38 else 1
        for members in households
    ]
    return acs_frame(
        households,
        typehugq=typehugq,
        spm_units=split_spm_units(households, movers, order=order),
        order=order,
    )


@settings(max_examples=150, deadline=None)
@given(split=_split_households(), data=st.data())
def test_on_the_split_partition_each_split_off_person_heads_their_unit(
    split, data
) -> None:
    """Option 1 (microcosm#1061): the reference unit keeps the household rule
    and each split-off person holds the role, whatever the row order; the role
    reads no age, and only group-quarters children lack a classified adult."""

    households, movers = split
    order = list(data.draw(st.permutations(range(_person_count(households)))))

    result = with_acs_spm_independence_role(
        _split_frame(households, movers, order=order)
    )

    person = result.frame.table("person")
    split_off = person["person_id"].isin(_person_ids(households, movers))
    role = person[NATIVE_SPM_ROLE]
    assert role.dtype == np.dtype(bool)
    assert role.tolist() == (person["RELSHIPP"].isin(ROLE_CODES) | split_off).tolist()
    holders = role.groupby(person["person_spm_unit_id"]).sum()
    assert holders.between(1, 2).all()
    receipt = result.provenance
    assert receipt["spm_units"] == len(households) + len(movers)
    assert sum(receipt["role_branches"].values()) == int(role.sum())
    if movers:
        assert receipt["role_branches"]["split_off_sole_person"] == len(movers)
        assert receipt["split_off_spm_units"] == len(movers)
        minors = sum(1 for index, member in movers if households[index][member][1] < 18)
        assert receipt["split_off_persons_aged_15_to_17"] == minors
    else:
        assert "split_off_spm_units" not in receipt
        assert "split_off_sole_person" not in receipt["role_branches"]
    gq_children = sum(
        1 for members in households if members[0][0] in (37, 38) and members[0][1] < 15
    )
    composition = check_spm_composition(result.frame)
    assert composition.details["n_units_without_classified_adult"] == gq_children
    assert receipt["group_quarters_units_without_classified_adult"] == gq_children
    # Age blindness: heads, spouses and split-off persons stay 15 or older.
    reaged = [
        [
            (
                code,
                data.draw(
                    st.integers(15, 99)
                    if code in (20, 21, 23) or (index, member) in movers
                    else st.integers(0, 99)
                ),
            )
            for member, (code, _age) in enumerate(members)
        ]
        for index, members in enumerate(households)
    ]
    again = with_acs_spm_independence_role(_split_frame(reaged, movers))
    assert (
        role_by_person(again.frame)
        .sort_index()
        .equals(role_by_person(result.frame).sort_index())
    )


@settings(max_examples=150, deadline=None)
@given(households=_households(), data=st.data())
def test_role_is_the_relshipp_rule_under_any_order(households, data) -> None:
    order = data.draw(st.permutations(range(_person_count(households))))
    typehugq = [
        2 if members[0][0] == 37 else 3 if members[0][0] == 38 else 1
        for members in households
    ]
    frame = acs_frame(households, typehugq=typehugq, order=list(order))

    result = with_acs_spm_independence_role(frame)

    person = result.frame.table("person")
    role = person[NATIVE_SPM_ROLE]
    assert role.dtype == np.dtype(bool)
    assert not role.isna().any()
    assert role.tolist() == person["RELSHIPP"].isin(ROLE_CODES).tolist()
    holders = role.groupby(person["person_spm_unit_id"]).sum()
    assert holders.between(1, 2).all()
    assert result.provenance["role_true_persons"] == int(role.sum())
    assert sum(result.provenance["role_branches"].values()) == int(role.sum())
    unordered = with_acs_spm_independence_role(acs_frame(households))
    assert (
        role_by_person(result.frame)
        .sort_index()
        .equals(role_by_person(unordered.frame).sort_index())
    )


@settings(max_examples=150, deadline=None)
@given(households=_households(), data=st.data())
def test_role_never_reads_age(households, data) -> None:
    # Heads and spouses of housing units stay 15 or older, so no unit is
    # refused; every other age, a group-quarters person's included, is free.
    reaged = [
        [
            (
                code,
                data.draw(
                    st.integers(15, 99) if code in (20, 21, 23) else st.integers(0, 99)
                ),
            )
            for code, _age in members
        ]
        for members in households
    ]

    first = with_acs_spm_independence_role(acs_frame(households))
    second = with_acs_spm_independence_role(acs_frame(reaged))

    assert role_by_person(first.frame).equals(role_by_person(second.frame))


@settings(max_examples=150, deadline=None)
@given(households=_households())
def test_only_group_quarters_children_lack_a_classified_adult(households) -> None:
    result = with_acs_spm_independence_role(acs_frame(households))

    gq_children = sum(
        1 for members in households if members[0][0] in (37, 38) and members[0][1] < 15
    )
    assert result.provenance["group_quarters_units_without_classified_adult"] == (
        gq_children
    )
    composition = check_spm_composition(result.frame)
    assert composition.details["n_units_without_classified_adult"] == gq_children
    assert composition.details["role_source"] == "source_column"


@settings(max_examples=150, deadline=None)
@given(households=_households(), data=st.data())
def test_role_agrees_with_the_loader_cps_relationship_encoding(
    households, data
) -> None:
    """Differential: the ACS rule versus the loader's own ``A_EXPRRP`` recode.

    In CPS codes the ASEC-validated analog is ``A_EXPRRP`` 1/2 (reference
    person) or 3/4 (spouse), plus the sole person of a group-quarters record
    (``A_EXPRRP`` 14 in a household with no reference person).
    """

    frame = acs_frame(households)
    person = frame.table("person")
    raw = pd.DataFrame(
        {
            "household_id": person["person_household_id"].to_numpy(),
            "SPORDER": person.groupby("person_household_id").cumcount() + 1,
            "AGEP": person["age"].astype(int),
            "RELSHIPP": person["RELSHIPP"],
            "SEX": [data.draw(st.sampled_from((1, 2))) for _ in range(len(person))],
        }
    )
    married = raw["RELSHIPP"].isin((21, 23)).groupby(raw["household_id"]).transform(
        "any"
    ) & raw["RELSHIPP"].isin((20, 21, 23))
    raw["MAR"] = np.where(married, 1, 5)
    encoded = acs_pums._with_structural_columns(raw)
    has_reference = (
        encoded["RELSHIPP"].eq(20).groupby(encoded["household_id"]).transform("any")
    )
    sole = encoded.groupby("household_id")["household_id"].transform("size").eq(1)
    oracle = encoded["A_EXPRRP"].isin((1, 2, 3, 4)) | (
        encoded["A_EXPRRP"].eq(14) & sole & ~has_reference
    )

    result = with_acs_spm_independence_role(frame)

    assert result.frame.table("person")[NATIVE_SPM_ROLE].tolist() == oracle.tolist()
