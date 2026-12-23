"""Property tests for the PUF income-rank and participation predictors (#982).

The rank share decides which PUF return's income vector each survey unit can
draw, so its invariants are stated and checked for arbitrary inputs:

- every share lies strictly between 0 and 1 when weights are positive;
- the weighted mean share is exactly one half (the midpoint convention);
- a higher value never gets a larger share, and tied values share one;
- reordering the rows or rescaling the weights changes nothing;
- rows with a missing value are excluded and do not move anyone else's rank;
- the vectorized implementation equals the definition computed pairwise;
- a survey unit's dependents, whatever they earn, move only its size and its
  dependent count (microcosm#2105).

Hypothesis is a workspace dev dependency; the clean-wheel lane installs only
pytest, where this module skips.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

hypothesis = pytest.importorskip("hypothesis")
st = pytest.importorskip("hypothesis.strategies")
given = hypothesis.given
settings = hypothesis.settings

from microcosm.build.us_runtime import (  # noqa: E402
    clone_us_frame_for_puf_support,
    puf_support,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights  # noqa: E402

_rank = puf_support._weighted_top_rank_share

# Few distinct values so ties are common; weights span survey-like magnitudes.
_values = st.lists(
    st.sampled_from([0.0, 1.0, 2.5, 10.0, 1e6, -3.0]), min_size=1, max_size=40
)


@st.composite
def _values_and_weights(draw, *, allow_zero_weight: bool = False):
    values = draw(_values)
    low = 0.0 if allow_zero_weight else 1e-3
    weights = draw(
        st.lists(
            st.floats(min_value=low, max_value=5e3, allow_nan=False),
            min_size=len(values),
            max_size=len(values),
        )
    )
    if sum(weights) <= 0:
        weights[0] = 1.0
    return np.asarray(values), np.asarray(weights)


def _reference(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The definition, pairwise: weight above plus half the tie group, over W."""

    total = weights.sum()
    return np.asarray(
        [
            (weights[values > value].sum() + weights[values == value].sum() / 2) / total
            for value in values
        ]
    )


@settings(max_examples=300, deadline=None)
@given(_values_and_weights(allow_zero_weight=True))
def test_rank_equals_the_pairwise_definition(case) -> None:
    values, weights = case
    np.testing.assert_allclose(_rank(values, weights), _reference(values, weights))


@settings(max_examples=300, deadline=None)
@given(_values_and_weights())
def test_rank_is_bounded_centred_monotone_and_tie_consistent(case) -> None:
    values, weights = case
    shares = _rank(values, weights)
    assert np.all((shares > 0) & (shares < 1))
    assert np.average(shares, weights=weights) == pytest.approx(0.5, abs=1e-9)
    for i in range(len(values)):
        for j in range(len(values)):
            if values[i] > values[j]:
                assert shares[i] < shares[j]
            elif values[i] == values[j]:
                assert shares[i] == shares[j]


@settings(max_examples=200, deadline=None)
@given(_values_and_weights(), st.randoms(use_true_random=False))
def test_rank_ignores_row_order_and_weight_scale(case, random) -> None:
    values, weights = case
    shares = _rank(values, weights)
    order = list(range(len(values)))
    random.shuffle(order)
    np.testing.assert_allclose(_rank(values[order], weights[order]), shares[order])
    np.testing.assert_allclose(_rank(values, weights * 0.5), shares)
    np.testing.assert_allclose(_rank(values, weights * 1_000.0), shares)


@settings(max_examples=200, deadline=None)
@given(_values_and_weights(), st.data())
def test_missing_rows_are_excluded_without_moving_the_rest(case, data) -> None:
    values, weights = case
    missing = np.asarray(
        data.draw(st.lists(st.booleans(), min_size=len(values), max_size=len(values)))
    )
    if missing.all():
        missing[0] = False
    with_gaps = np.where(missing, np.nan, values)
    shares = _rank(with_gaps, weights)
    assert np.isnan(shares[missing]).all()
    np.testing.assert_allclose(
        shares[~missing], _rank(values[~missing], weights[~missing])
    )


_amounts = st.one_of(
    st.just(0.0),
    st.floats(min_value=-1e7, max_value=1e7, allow_nan=False),
    st.just(float("nan")),
)


@settings(max_examples=300, deadline=None)
@given(st.lists(st.tuples(_amounts, _amounts), min_size=1, max_size=30))
def test_earnings_flag_is_any_nonzero_and_keeps_missing(rows) -> None:
    wages = np.asarray([row[0] for row in rows])
    self_employment = np.asarray([row[1] for row in rows])
    flag = puf_support._earnings_indicator([wages, self_employment])
    missing = np.isnan(wages) | np.isnan(self_employment)
    assert np.isnan(flag[missing]).all()
    expected = ((wages != 0) | (self_employment != 0)).astype(float)
    np.testing.assert_array_equal(flag[~missing], expected[~missing])


def _features(units: list[list[tuple[str, float, float]]]) -> pd.DataFrame:
    """Predictors of survey units of ``(role, wage, interest)`` people."""

    ids = np.arange(1, len(units) + 1, dtype="int64")
    people = [person for unit in units for person in unit]
    unit_of_person = np.repeat(ids, [len(unit) for unit in units])
    person_ids = np.arange(1, len(people) + 1, dtype="int64")
    links = ("household", "tax_unit", "spm_unit", "family")
    zeros = np.zeros(len(people))
    tables = {
        "person": pd.DataFrame(
            {
                "person_id": person_ids,
                **{f"person_{entity}_id": unit_of_person for entity in links},
                "person_marital_unit_id": person_ids,
                "age": np.full(len(people), 45, dtype="int64"),
                "is_female": np.zeros(len(people), dtype=bool),
                "tax_unit_role_input": [role for role, _, _ in people],
                "employment_income_before_lsr": [wage for _, wage, _ in people],
                "self_employment_income_before_lsr": zeros,
                "taxable_interest_income": [interest for _, _, interest in people],
                "qualified_dividend_income": zeros,
                "non_qualified_dividend_income": zeros,
                "short_term_capital_gains": zeros,
                "long_term_capital_gains_before_response": zeros,
            }
        ),
        "household": pd.DataFrame({"household_id": ids, "state_fips": 8}),
        "tax_unit": pd.DataFrame({"tax_unit_id": ids, "filing_status_input": "SINGLE"}),
        "spm_unit": pd.DataFrame({"spm_unit_id": ids}),
        "family": pd.DataFrame({"family_id": ids}),
        "marital_unit": pd.DataFrame({"marital_unit_id": person_ids}),
    }
    frame = clone_us_frame_for_puf_support(
        Frame(
            tables,
            US_SCHEMA,
            {"household": Weights(np.ones(len(units)), WeightKind.DESIGN)},
        )
    )
    return puf_support._tax_unit_feature_frame(
        frame, puf_support.PUF_TAX_DETAIL_DEFAULT_PREDICTORS
    )


# Whole dollars, with zero common.
_dollars = st.one_of(st.just(0.0), st.integers(-50_000, 500_000).map(float))


@settings(max_examples=60, deadline=None)
@given(st.data())
def test_dependents_move_only_unit_size_and_dependent_count(data) -> None:
    filers, dependents = [], []
    for _ in range(data.draw(st.integers(1, 5))):
        roles = data.draw(st.sampled_from([("HEAD",), ("HEAD", "SPOUSE")]))
        count = data.draw(st.integers(0, 3))
        filers.append([(r, data.draw(_dollars), data.draw(_dollars)) for r in roles])
        dependents.append(
            [("DEPENDENT", data.draw(_dollars), data.draw(_dollars))] * count
        )
    alone = _features(filers)
    together = _features(
        [unit + extra for unit, extra in zip(filers, dependents, strict=True)]
    )
    counts = ["puf_predictor_tax_unit_person_count", "puf_predictor_dependent_count"]
    pd.testing.assert_frame_equal(
        together.drop(columns=counts), alone.drop(columns=counts), check_exact=True
    )
    # Both halves of the frame hold every unit once, in the same order.
    added = np.tile([float(len(extra)) for extra in dependents], 2)
    for column in counts:
        np.testing.assert_array_equal(together[column] - alone[column], added)
