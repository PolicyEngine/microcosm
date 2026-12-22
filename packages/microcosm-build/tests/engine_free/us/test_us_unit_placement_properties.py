"""Property tests for placing a tax unit's total on its filers (microcosm#2105).

For arbitrary tax units, roles, own amounts and masks:

- a unit has one carrier when a filer is allowed and none otherwise, and the
  carrier is the best-placed allowed filer;
- the filers' amounts add up to the unit's total when a filer is allowed, and
  the total is dropped and recorded when none is;
- nobody holds an amount of the opposite sign to the total, or more than it;
- a dependent's own amounts change nothing;
- own amounts of one sign give the plain split by own amounts;
- shuffling the rows changes nobody's amount and not the record.

Hypothesis is a workspace dev dependency; the clean-wheel lane installs only
pytest, where this module skips.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

hypothesis = pytest.importorskip("hypothesis")
st = pytest.importorskip("hypothesis.strategies")
given = hypothesis.given
settings = hypothesis.settings

from microcosm.build.us_runtime.unit_placement import (  # noqa: E402
    UnitTotalSplit,
    split_unit_totals,
    tax_unit_carrier_mask,
)

# Whole cents, with zero common, as survey and tax amounts are.
_dollars = st.one_of(
    st.just(0.0), st.integers(-10_000_000, 10_000_000).map(lambda cents: cents / 100)
)


@dataclass(frozen=True)
class _Case:
    units: np.ndarray
    roles: np.ndarray
    own: np.ndarray
    basis: np.ndarray
    allowed: np.ndarray
    totals: pd.Series
    weights: pd.Series
    nonnegative: bool

    @property
    def filers(self) -> np.ndarray:
        return self.roles != "DEPENDENT"

    def split(self, order: np.ndarray | None = None, **changed) -> UnitTotalSplit:
        rows = np.arange(len(self.units)) if order is None else order
        own = changed.get("own", self.own)
        basis = changed.get("basis", self.basis)
        return split_unit_totals(
            self.units[rows],
            self.roles[rows],
            totals=self.totals,
            unit_weights=self.weights,
            own=own[rows],
            allowed=self.allowed[rows],
            basis=basis[rows],
            nonnegative=self.nonnegative,
        )


@st.composite
def _cases(draw) -> _Case:
    units: list[int] = []
    roles: list[str] = []
    unit_ids = draw(
        st.lists(st.integers(1, 10**6), min_size=1, max_size=4, unique=True)
    )
    for unit_id in unit_ids:
        members = [
            *(["HEAD"] if draw(st.integers(0, 9)) else []),
            *(["SPOUSE"] if draw(st.booleans()) else []),
            *(["DEPENDENT"] * draw(st.integers(0, 3))),
        ] or ["DEPENDENT"]
        members = draw(st.permutations(members))
        units += [unit_id] * len(members)
        roles += members
    rows = len(units)
    nonnegative = draw(st.booleans())
    totals = [draw(_dollars) for _ in unit_ids]
    return _Case(
        units=np.asarray(units),
        roles=np.asarray(roles, dtype=object),
        own=np.asarray([draw(_dollars) for _ in range(rows)]),
        basis=np.asarray([draw(_dollars) for _ in range(rows)]),
        allowed=np.asarray([draw(st.integers(0, 4)) > 0 for _ in range(rows)]),
        totals=pd.Series(
            [abs(total) for total in totals] if nonnegative else totals,
            index=unit_ids,
        ),
        weights=pd.Series(
            [draw(st.integers(1, 5_000)) + 0.5 for _ in unit_ids], index=unit_ids
        ),
        nonnegative=nonnegative,
    )


@settings(max_examples=200, deadline=None)
@given(_cases())
def test_the_carrier_is_the_best_placed_allowed_filer(case: _Case) -> None:
    carriers = tax_unit_carrier_mask(case.units, case.roles, allowed=case.allowed)
    for unit in case.totals.index:
        rows = case.units == unit
        allowed_roles = set(case.roles[rows & case.allowed])
        expected = next(
            ([role] for role in ("HEAD", "SPOUSE") if role in allowed_roles), []
        )
        assert case.roles[rows & carriers].tolist() == expected


@settings(max_examples=300, deadline=None)
@given(_cases())
def test_filers_hold_the_total_or_it_is_recorded_as_dropped(case: _Case) -> None:
    split = case.split()
    holders = case.filers & case.allowed
    assert (split.amounts[~holders] == 0.0).all()
    dropped = []
    for unit, total in case.totals.items():
        rows = case.units == unit
        if (rows & holders).any():
            assert split.amounts[rows].sum() == pytest.approx(total, abs=1e-6)
        else:
            assert (split.amounts[rows] == 0.0).all()
            if total != 0.0:
                dropped.append(total * case.weights[unit])
    assert split.dropped.units == len(dropped)
    assert split.dropped.weighted_dollars == pytest.approx(sum(dropped), abs=1e-3)
    assert split.dropped.weighted_absolute_dollars == pytest.approx(
        sum(map(abs, dropped)), abs=1e-3
    )


@settings(max_examples=300, deadline=None)
@given(_cases())
def test_no_amount_opposes_or_exceeds_the_total(case: _Case) -> None:
    amounts = case.split().amounts
    total = case.totals.loc[case.units].to_numpy()
    assert (amounts * np.sign(total) >= 0.0).all()
    assert (np.abs(amounts) <= np.abs(total) + 1e-6).all()


@settings(max_examples=200, deadline=None)
@given(_cases(), st.integers(-(10**9), 10**9))
def test_a_dependents_own_amounts_change_nothing(case: _Case, amount: int) -> None:
    before = case.split()
    after = case.split(
        own=np.where(case.filers, case.own, float(amount)),
        basis=np.where(case.filers, case.basis, float(abs(amount))),
    )
    np.testing.assert_array_equal(after.amounts, before.amounts)
    assert after.dropped == before.dropped


@settings(max_examples=200, deadline=None)
@given(_cases(), st.sampled_from([-1.0, 1.0]))
def test_own_amounts_of_one_sign_give_the_plain_split(case: _Case, sign: float) -> None:
    own = np.abs(case.own) * (1.0 if case.nonnegative else sign)
    amounts = case.split(own=own).amounts
    holders = case.filers & case.allowed
    for unit, total in case.totals.items():
        rows = (case.units == unit) & holders
        if own[rows].any():
            np.testing.assert_array_equal(
                amounts[rows], total * own[rows] / own[rows].sum()
            )


@settings(max_examples=200, deadline=None)
@given(_cases(), st.randoms(use_true_random=False))
def test_row_order_changes_nobodys_amount(case: _Case, random) -> None:
    order = list(range(len(case.units)))
    random.shuffle(order)
    before = case.split()
    after = case.split(np.asarray(order))
    np.testing.assert_array_equal(after.amounts, before.amounts[order])
    assert after.dropped == before.dropped
