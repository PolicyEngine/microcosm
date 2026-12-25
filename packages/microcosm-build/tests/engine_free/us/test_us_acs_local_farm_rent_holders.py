"""Farm rent holders on invented ACS returns, held to an invented donor's share."""

from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from microcosm.build.spec_engine.seeds import LEGACY_V1_1_PROTOCOL
from microcosm.build.stochastic_assignment import keyed_tie_uniforms
from microcosm.build.us_runtime import acs_local_farm_rent_holders as farm
from microcosm.build.us_runtime import acs_multispine
from microcosm.build.us_runtime.acs_local_dependent_income import (
    acs_local_dependent_income_signal_gate,
    with_acs_local_dependent_income,
)
from microcosm.build.us_runtime.base_pool import with_optional_acs_spine
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_acs_staging_steps import (
    pooled_staging_frame,
    run_staging_steps,
)

_FARM = "farm_rent_income"
_FLAG = "farm_rent_income_would_be_qualified"
_KEY = farm.ACS_LOCAL_FARM_RENT_HOLDERS_KEY
_SIGNS = {"positive": 1, "negative": -1}


def _frame(head, *, spouse=0.0, dependent=0.0, weights=1.0) -> Frame:
    """One return per household: a head, a spouse and a dependent."""

    n = len(head)
    ids = np.arange(1, n + 1)
    amounts = np.column_stack(
        [np.broadcast_to(values, n) for values in (head, spouse, dependent)]
    ).ravel()
    rows = np.arange(3 * n)
    person = pd.DataFrame(
        {
            "person_id": rows + 1,
            **{
                US_SCHEMA.membership_column(group): np.repeat(ids, 3)
                for group in US_SCHEMA.group_entities
            },
            "tax_unit_role_input": np.tile(["HEAD", "SPOUSE", "DEPENDENT"], n),
            "age": np.tile([50.0, 48.0, 20.0], n),
            _FARM: amounts.astype(float),
            _FLAG: rows % 2 == 0,
            "rental_income": 10.0 * rows - 40.0,
            "long_term_capital_gains_before_response": 7.0 * rows - 30.0,
            "farm_operations_income": np.where(rows % 5, 0.0, -3.0),
        }
    )
    return Frame(
        {
            "person": person,
            **{
                group: pd.DataFrame({US_SCHEMA.id_column(group): ids})
                for group in US_SCHEMA.group_entities
            },
        },
        US_SCHEMA,
        {"household": Weights(np.broadcast_to(weights, n) * 1.0, WeightKind.DESIGN)},
    )


def _thin(frame: Frame, donor: Frame):
    return farm.with_acs_local_farm_rent_holders(frame, farm.farm_rent_returns(donor))


def _cells(frame: Frame, column: str = _FARM) -> np.ndarray:
    return frame.person.sort_values("person_id")[column].to_numpy().reshape(-1, 3)


def _filers(frame: Frame) -> np.ndarray:
    return _cells(frame)[:, :2].sum(axis=1)


def _assert_only_farm_rent_falls(before: Frame, after: Frame) -> None:
    """No other cell moves, nobody gains, and what stays is the same amount."""

    for entity in before.entities:
        expected, actual = before.table(entity), after.table(entity)
        if entity == "person":
            expected = expected.drop(columns=_FARM)
            actual = actual.drop(columns=_FARM)
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    np.testing.assert_array_equal(
        after.weights_for("household").values, before.weights_for("household").values
    )
    old, new = before.person[_FARM].to_numpy(), after.person[_FARM].to_numpy()
    assert ((new == old) | (new == 0)).all()
    assert after.person[_FARM].dtype == before.person[_FARM].dtype


@pytest.mark.parametrize(
    "drawn,donor,holders",
    [
        pytest.param([4, 4, -6, 0], [9, -7, 0, 0], (15, 15), id="too many gains"),
        pytest.param([4, -6, -6, 0], [9, -7, 0, 0], (15, 15), id="too many losses"),
        pytest.param([4, 4, -6, -6], [9, -7, 0, 0], (15, 15), id="too many of both"),
        pytest.param([4, -6, 0, 0], [9, -7, 0, 0], (15, 15), id="as many"),
        pytest.param([4, -6, 0, 0], [9, 9, -7, -7], (15, 15), id="fewer"),
        pytest.param([4, 4, -6, -6], [9, 0, 0, 0], (15, 0), id="donor has no loss"),
        pytest.param([4, 4, -6, -6], [-7, 0, 0, 0], (0, 15), id="donor has no gain"),
        pytest.param([4, 4, -6, -6], [0, 0, 0, 0], (0, 0), id="donor has neither"),
    ],
)
def test_holders_fall_to_the_donors_share_of_each_sign(drawn, donor, holders) -> None:
    before = _frame(np.tile(drawn, 15))
    original = before.person.copy()
    after, receipt = _thin(before, _frame(donor))
    pd.testing.assert_frame_equal(before.person, original)
    _assert_only_farm_rent_falls(before, after)
    counts = {leg: (sign * _filers(after) > 0).sum() for leg, sign in _SIGNS.items()}
    assert tuple(counts.values()) == holders
    assert receipt["acs_after"] == {
        "tax_units": counts,
        "weighted_tax_units": counts,
        "rates": {leg: count / 60 for leg, count in counts.items()},
    }
    assert receipt["acs_before"]["tax_units"] == {
        leg: 15 * sum(sign * value > 0 for value in drawn)
        for leg, sign in _SIGNS.items()
    }
    assert receipt["donor"]["rates"] == {
        leg: sum(sign * value > 0 for value in donor) / 4
        for leg, sign in _SIGNS.items()
    }
    assert receipt["people_cleared"] == (_filers(before) != 0).sum() - sum(holders)
    assert json.loads(json.dumps(receipt, allow_nan=False)) == receipt


_amount = st.integers(-4, 4)
_returns = st.lists(
    st.tuples(_amount, _amount, _amount, st.integers(1, 9)), min_size=1, max_size=25
)


@settings(max_examples=150, deadline=None)
@given(_returns, _returns, st.randoms(use_true_random=False))
# Every return holds a gain, and the donor has only losses.
@example([(3, 0, 0, 2), (1, 1, 2, 5)], [(-1, 0, 0, 1), (0, 0, 4, 1)], None)
def test_each_sign_ends_at_the_donors_share_by_weight(drawn, donor, random) -> None:
    head, spouse, dependent, weights = np.array(drawn).T
    before = _frame(head, spouse=spouse, dependent=dependent, weights=weights)
    donor_head, donor_spouse, donor_dependent, donor_weights = np.array(donor).T
    base = _frame(
        donor_head,
        spouse=donor_spouse,
        dependent=donor_dependent,
        weights=donor_weights,
    )
    after, receipt = _thin(before, base)
    _assert_only_farm_rent_falls(before, after)
    np.testing.assert_array_equal(_cells(after)[:, 2], dependent)

    totals = head + spouse
    kept = _filers(after)
    for leg, sign in _SIGNS.items():
        share = donor_weights[sign * (donor_head + donor_spouse) > 0].sum()
        target = share * weights.sum() / donor_weights.sum()
        held, left = weights[sign * totals > 0], weights[sign * kept > 0]
        if held.sum() <= target:
            np.testing.assert_array_equal(
                kept[sign * totals > 0], totals[sign * totals > 0]
            )
        elif not share:
            assert not len(left)
        else:
            # At the share, or over it by less than the return that crosses it.
            assert left.sum() >= target * (1 - 1e-12)
            assert left.sum() - left.max() < target
        assert receipt["acs_after"]["weighted_tax_units"][leg] == left.sum()
        assert receipt["acs_after"]["rates"][leg] == left.sum() / weights.sum()
    # A return goes as a whole, or it stays as a whole.
    gone = (kept == 0) & (totals != 0)
    assert (_cells(after)[gone, :2] == 0).all()
    np.testing.assert_array_equal(_cells(after)[~gone], _cells(before)[~gone])

    # Nothing is left to take off, and the order of the people doesn't matter.
    again, _ = _thin(after, base)
    np.testing.assert_array_equal(_cells(again), _cells(after))
    order = list(range(len(before.person)))
    if random is not None:
        random.shuffle(order)
    shuffled = before.replace_tables(
        person=before.person.iloc[order].reset_index(drop=True)
    )
    np.testing.assert_array_equal(_cells(_thin(shuffled, base)[0]), _cells(after))


def test_the_order_is_a_draw_of_its_own_and_ignores_the_amounts() -> None:
    ids = np.arange(1, 401)
    donor = _frame([1.0, 0.0])
    small = np.where(ids % 2, 1.0, 1000.0)
    for amounts in (small, small[::-1], np.ones(400)):
        kept = _filers(_thin(_frame(amounts), donor)[0]) != 0
        draws = keyed_tie_uniforms(ids, seed=26, salt="acs_local_farm_rent_holders")
        np.testing.assert_array_equal(
            ids[kept], np.sort(ids[np.argsort(draws)[: len(ids) // 2]])
        )
    # The national orders are other draws, so no return is chosen twice over.
    others = {
        part.removeprefix("literal_salt=")
        for site in LEGACY_V1_1_PROTOCOL.sites
        for part in site.seed_material
        if part.startswith("literal_salt=")
    }
    assert {"puf_rental_carriers", "puf_farm_rent_carriers"} <= others
    assert farm.ACS_LOCAL_FARM_RENT_HOLDERS_SALT not in others


def test_a_couple_is_one_return_and_a_dependent_is_none() -> None:
    # Each spouse of the first ten returns drew a gain. Return 11 nets to a loss.
    head = np.r_[np.full(10, 5.0), 2.0, np.zeros(9)]
    spouse = np.r_[np.full(10, 3.0), -6.0, np.zeros(9)]
    dependent = np.r_[np.zeros(12), np.full(8, 4.0)]
    before = _frame(head, spouse=spouse, dependent=dependent)
    # A quarter of the donor's returns have a gain, as one holder or as two.
    donor = _frame([6.0, 0, 0, 0], spouse=[1.0, 0, 0, 0], dependent=[0, 9.0, 0, 0])
    after, receipt = _thin(before, donor)
    assert receipt["donor"]["tax_units"] == {"positive": 1, "negative": 0}
    assert receipt["acs_before"]["tax_units"] == {"positive": 10, "negative": 1}
    assert receipt["acs_after"]["tax_units"] == {"positive": 5, "negative": 0}
    assert receipt["people_cleared"] == 2 * 5 + 2
    assert receipt["dependents_kept"] == {"people": 8, "weighted_people": 8.0}
    np.testing.assert_array_equal(_cells(after)[:, 2], dependent)


def test_dependents_still_add_up_to_their_answers() -> None:
    """The dependents' step sets their amounts to the survey answer. This step
    follows it and leaves them there, so both gates pass on what it returns."""

    n = 40
    drawn = _frame(np.full(n, 5.0), dependent=5.0).with_columns(
        "person",
        taxable_interest_income=np.tile([1.0, 0.0, 15.0], n),
        taxable_private_pension_income=np.tile([1.0, 0.0, 0.0], n),
        miscellaneous_income=np.tile([1.0, 0.0, 0.0], n),
        acs_interest_dividend_rental_income=np.tile([0.0, 0.0, 400.0], n),
        acs_retirement_income=0.0,
        OIP=0.0,
        ADJINC=1_000_000.0,
        rental_income=0.0,
    )
    answered, answers = with_acs_local_dependent_income(drawn)
    share = _cells(answered)[:, 2]
    assert (share == 100).all()
    donor = _frame([1.0, 0, 0, 0])
    after, receipt = _thin(answered, donor)
    assert receipt["acs_after"]["tax_units"]["positive"] == n / 4
    assert receipt["dependents_kept"]["people"] == n
    np.testing.assert_array_equal(_cells(after)[:, 2], share)
    gate = acs_local_dependent_income_signal_gate(
        after, acs_rows=np.ones(3 * n, dtype=bool), receipt=answers
    )
    assert gate.passed, gate.failures


def test_a_blank_reads_as_none_and_stays_blank() -> None:
    frame = _frame([5.0, 5.0, np.nan])
    after, receipt = _thin(frame, _frame([0.0]))
    np.testing.assert_array_equal(_cells(after)[:, 0], [0.0, 0.0, np.nan])
    assert receipt["acs_before"]["tax_units"]["positive"] == 2


@pytest.mark.parametrize(
    "spoil,match",
    [
        (lambda p: p.drop(columns=_FARM), "need person column.*farm_rent_income"),
        (lambda p: p.drop(columns="tax_unit_role_input"), "tax_unit_role_input"),
        (lambda p: p.assign(tax_unit_role_input="OTHER"), "3 person.*malformed"),
        (lambda p: p.assign(**{_FARM: "x"}), "Unable to parse"),
    ],
)
def test_an_unreadable_half_is_refused(spoil, match) -> None:
    frame = _frame([5.0])
    spoilt = frame.replace_tables(person=spoil(frame.person))
    with pytest.raises(ValueError, match=match):
        farm.farm_rent_returns(spoilt)
    with pytest.raises(ValueError, match=match):
        _thin(spoilt, frame)


def _pooled(*, thinned: bool = True):
    """The real join of a donor and of ACS returns, with the step's receipt."""

    donor = _frame([6.0, -2.0, 0, 0, 0, 0, 0, 0], weights=np.arange(1, 9))
    acs = _frame(np.tile([4.0, 4.0, -3.0, 0.0], 10), weights=np.arange(1, 41))
    after, receipt = _thin(acs, donor)
    frame = with_optional_acs_spine(
        donor, after if thinned else acs, acs_share=0.8, max_peak_bytes=None
    )
    return frame, frame.person["person_spine"].eq("acs_2024_1yr").to_numpy(), receipt


def _with_farm_rent(frame: Frame, row: int, value: float) -> Frame:
    values = frame.person[_FARM].to_numpy(copy=True)
    assert values[row] != value
    values[row] = value
    return frame.with_columns("person", **{_FARM: values})


def test_the_gate_counts_both_halves_of_the_finished_file() -> None:
    frame, acs, receipt = _pooled()
    gate = farm.acs_local_farm_rent_holders_signal_gate(
        frame, acs_rows=acs, receipt=receipt
    )
    assert gate.passed, gate.failures
    assert gate.name == "acs_local_farm_rent_holders_signal"
    assert gate.details["acs"]["tax_units"] == receipt["acs_after"]["tax_units"]
    assert gate.details["donor"]["rates"] == pytest.approx(receipt["donor"]["rates"])
    json.dumps(dict(gate.details), allow_nan=False)

    def failures(changed, record=receipt):
        result = farm.acs_local_farm_rent_holders_signal_gate(
            changed, acs_rows=acs, receipt=record
        )
        assert not result.passed
        return "; ".join(result.failures)

    # A later step gives one ACS return farm rent, or changes the donor's rows.
    empty = np.flatnonzero(acs & frame.person[_FARM].eq(0).to_numpy())[0]
    assert "acs: the share of returns with positive" in failures(
        _with_farm_rent(frame, empty, 1.0)
    )
    assert "donor: the share of returns with negative" in failures(
        _with_farm_rent(frame, 3, 0.0)
    )
    # A receipt that agrees with an unthinned file doesn't pass either.
    everyone, _, _ = _pooled(thinned=False)
    honest = {**receipt, "acs_after": receipt["acs_before"]}
    message = failures(everyone, honest)
    assert "acs: positive farm rent is more common than on the donor's" in message
    assert "acs: negative farm rent is more common than on the donor's" in message
    assert "says" not in message
    assert failures(frame, None) == "Missing farm rent holder receipt."
    with pytest.raises(ValueError, match="aligned"):
        farm.acs_local_farm_rent_holders_signal_gate(
            frame, acs_rows=acs[:-1], receipt=receipt
        )


def _summary() -> dict:
    frame, acs, receipt = _pooled()
    gate = farm.acs_local_farm_rent_holders_signal_gate(
        frame, acs_rows=acs, receipt=receipt
    )
    return json.loads(
        json.dumps(
            {
                _KEY: receipt,
                f"{_KEY}_gate": {
                    "name": gate.name,
                    "passed": gate.passed,
                    "failures": list(gate.failures),
                    "details": dict(gate.details),
                },
            }
        )
    )


def test_a_current_record_passes_and_an_incomplete_one_does_not() -> None:
    summary = _summary()
    failures = farm.acs_local_farm_rent_holders_record_failures
    assert failures(summary) == []
    assert failures({}) == [
        "Missing farm rent holder receipt.",
        "The summary has no passing farm rent holder gate.",
    ]

    def spoilt(change) -> str:
        changed = copy.deepcopy(summary)
        change(changed)
        return " ".join(failures(changed))

    assert "method isn't" in spoilt(lambda s: s[_KEY].update(method="v0"))
    for block in ("donor", "acs_before", "acs_after"):
        assert f"no {block} rates by sign" in spoilt(lambda s, b=block: s[_KEY].pop(b))
        for value in (None, "0.1", True, -0.1, float("nan")):
            assert f"no {block} rates by sign" in spoilt(
                lambda s, b=block, v=value: s[_KEY][b]["rates"].update(negative=v)
            )
    for change in (
        {"name": "another"},
        {"passed": False},
        {"passed": "true"},
        {"failures": ["x"]},
    ):
        assert "no passing farm rent holder gate" in spoilt(
            lambda s, c=change: s[f"{_KEY}_gate"].update(c)
        )


def test_no_later_staging_step_reads_farm_rent() -> None:
    """Every step after the join gives the same file, whoever holds farm rent."""

    pooled = pooled_staging_frame()
    rows = np.arange(pooled.n("person"))
    files = []
    for values in (np.zeros(len(rows)), np.where(rows % 3, 0.0, 5_000.0 - 7 * rows)):
        done = run_staging_steps(pooled.with_columns("person", **{_FARM: values}))
        np.testing.assert_array_equal(done.person[_FARM], values)
        files.append(done)
    for entity in files[0].entities:
        tables = [frame.table(entity) for frame in files]
        if entity == "person":
            tables = [table.drop(columns=_FARM) for table in tables]
        pd.testing.assert_frame_equal(*tables, check_exact=True)


def test_the_pool_lane_leaves_the_step_off() -> None:
    options = acs_multispine.build_optional_acs_multispine.__kwdefaults__
    assert options["farm_rent_holders"] is False
