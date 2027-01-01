"""The farm rent rule together with the split of each person's own INTP answer."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.us_runtime import acs_local_farm_rent_holders as farm
from microcosm.build.us_runtime.acs_own_investment import (
    ANSWER,
    PARTS,
    require_own_investment,
    with_own_investment,
    with_own_investment_and_farm_rent_holders,
)
from microcosm.build.us_runtime.base_pool import with_optional_acs_spine
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

_FARM, _INTEREST, _RENT = "farm_rent_income", "taxable_interest_income", "rental_income"


def _returns(rows, weights=1.0) -> Frame:
    """Couples: each row holds the head's and the spouse's (answer, draws)."""

    n = len(rows)
    ids = np.arange(1, n + 1)
    person = pd.DataFrame(
        [
            {
                **dict.fromkeys(PARTS, 0.0),
                ANSWER: float(answer),
                "tax_unit_role_input": role,
                "age": 50.0,
                **draws,
            }
            for couple in rows
            for role, (answer, draws) in zip(("HEAD", "SPOUSE"), couple, strict=True)
        ]
    ).assign(person_id=np.arange(1, 2 * n + 1))
    for group in US_SCHEMA.group_entities:
        person[US_SCHEMA.membership_column(group)] = np.repeat(ids, 2)
    tables = {
        group: pd.DataFrame({US_SCHEMA.id_column(group): ids})
        for group in US_SCHEMA.group_entities
    }
    tables["household"]["state_fips"] = np.where(ids % 2, 6, 36)
    return Frame(
        {"person": person, **tables},
        US_SCHEMA,
        {"household": Weights(np.broadcast_to(weights, n) * 1.0, WeightKind.DESIGN)},
    )


NOBODY = (0, {})
#: One return in four has a gain and one in four a loss.
DONOR = [((9, {_FARM: 9.0}), NOBODY), ((0, {_FARM: -7.0}), NOBODY)] + [
    (NOBODY, NOBODY)
] * 2
#: The head's gain is smaller than the spouse's loss, which the split drops.
MIXED = ((50, {_FARM: 50.0}), (0, {_FARM: -100.0}))
ONLY_FARM_RENT = ((80, {_FARM: 20.0}), NOBODY)
BOTH = ((90, {_FARM: 10.0, _INTEREST: 20.0}), (-30, {_RENT: 5.0}))
ROWS = [MIXED, ONLY_FARM_RENT, BOTH, (NOBODY, NOBODY)] * 10


def _donor(rows=DONOR):
    return farm.farm_rent_returns(_returns(rows))


def _gate(after: Frame, receipt, donor=DONOR):
    """The staging's own gate, on the finished file with the donor's half."""

    # Pooling empties the frames it joins.
    copy = after.replace_tables(
        **{entity: after.table(entity).copy() for entity in after.entities}
    )
    frame = with_optional_acs_spine(
        _returns(donor), copy, acs_share=0.5, max_peak_bytes=None
    )
    return farm.acs_local_farm_rent_holders_signal_gate(
        frame,
        acs_rows=frame.person["person_spine"].eq("acs_2024_1yr").to_numpy(),
        receipt=receipt,
    )


def _requires(frame: Frame) -> None:
    require_own_investment(frame.person, np.ones(len(frame.person), dtype=bool))


def test_both_rules_hold_on_the_finished_file() -> None:
    before = _returns(ROWS)
    original = before.person.copy()
    after, own, rent = with_own_investment_and_farm_rent_holders(before, _donor())
    pd.testing.assert_frame_equal(before.person, original)
    _requires(after)
    gate = _gate(after, rent)
    assert gate.passed, gate.failures
    # Every return of the first three kinds has a gain once its answer is split.
    assert rent["acs_before"]["tax_units"] == {"positive": 30, "negative": 0}
    assert rent["acs_after"]["tax_units"] == {"positive": 10, "negative": 0}

    people = after.person
    alone = people.iloc[2::8]
    # Without farm rent, the whole answer is interest.
    assert set(zip(alone[_FARM], alone[_INTEREST], strict=True)) == {(80, 0), (0, 80)}
    shared = people.iloc[4::8]
    assert set(zip(shared[_FARM], shared[_INTEREST], strict=True)) == {
        (30, 60),
        (0, 90),
    }
    assert (people.iloc[5::8][_RENT] == -30).all()
    others = [column for column in people if column not in PARTS]
    pd.testing.assert_frame_equal(people[others], original[others])


def _entry(people: pd.DataFrame, column: str, sign: int) -> dict:
    """One sign of a column, counted without the code under test."""

    held = people[sign * people[column] > 0]
    return {
        "people": len(held),
        "weighted_people": held["weight"].sum(),
        "dollars": held[column].sum(),
        "weighted_dollars": (held[column] * held["weight"]).sum(),
    }


def test_the_receipt_goes_from_the_draws_to_the_finished_split() -> None:
    weights = np.arange(1, len(ROWS) + 1)
    before = _returns(ROWS, weights)
    after, own, _ = with_own_investment_and_farm_rent_holders(before, _donor())
    json.dumps(own, allow_nan=False)
    assert own.keys() == with_own_investment(before)[1].keys()
    assert own["states"].keys() == {"06", "36"}
    for name, frame in (("before", before), ("after", after)):
        home = frame.person["person_household_id"]
        people = frame.person.assign(
            weight=weights[home - 1], state=np.where(home % 2, "06", "36")
        )
        groups = {"all": people, **dict(tuple(people.groupby("state")))}
        for place, group in groups.items():
            receipt = own["all"] if place == "all" else own["states"][place]
            assert receipt.keys() == set(PARTS)
            for column in PARTS:
                for leg, sign in (("positive", 1), ("negative", -1)):
                    assert receipt[column][name][leg] == pytest.approx(
                        _entry(group, column, sign)
                    ), (place, column, name, leg)


def test_neither_rule_alone_holds_after_the_other() -> None:
    before = _returns(ROWS)
    thinned, receipt = farm.with_acs_local_farm_rent_holders(before, _donor())
    split, _ = with_own_investment(thinned)
    _requires(split)
    # The split drops the spouses' losses, so losses become gains.
    assert not _gate(split, receipt).passed

    split, _ = with_own_investment(before)
    thinned, receipt = farm.with_acs_local_farm_rent_holders(split, _donor())
    assert _gate(thinned, receipt).passed
    with pytest.raises(ValueError, match="split does not match"):
        _requires(thinned)


_PERSON = st.tuples(
    st.integers(-50, 200),
    st.fixed_dictionaries(
        {
            _FARM: st.integers(-90, 90).map(float),
            _INTEREST: st.integers(0, 90).map(float),
            _RENT: st.integers(-90, 90).map(float),
        }
    ),
)


@settings(max_examples=60, deadline=None)
@given(
    rows=st.lists(st.tuples(_PERSON, _PERSON), min_size=1, max_size=12),
    donor=st.lists(st.tuples(_PERSON, _PERSON), min_size=1, max_size=6),
)
def test_both_rules_hold_for_any_draws(rows, donor) -> None:
    after, _, receipt = with_own_investment_and_farm_rent_holders(
        _returns(rows), _donor(donor)
    )
    _requires(after)
    gate = _gate(after, receipt, donor)
    assert gate.passed, gate.failures
