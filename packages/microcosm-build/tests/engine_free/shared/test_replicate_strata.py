"""Arithmetic within each replicate of a population (microcosm#1815).

Invented numbers only.
"""

from __future__ import annotations

import numpy as np
import pytest

from microcosm.build.replicate_strata import (
    ReplicateStratum,
    replicate_strata,
    within_replicates,
)


def _weighted_rank(weights: np.ndarray) -> np.ndarray:
    """A statistic that pools: each row's share of weight at or below it."""

    order = np.argsort(weights, kind="stable")
    ranks = np.empty(len(weights))
    ranks[order] = np.cumsum(weights[order]) / weights.sum()
    return ranks


def test_one_replicate_is_every_row_in_order_at_a_factor_of_one() -> None:
    for labels in (None, np.zeros(5, dtype=np.int64)):
        (stratum,) = replicate_strata(labels, rows=5)
        assert stratum.replicate == 0
        assert stratum.rows.tolist() == [0, 1, 2, 3, 4]
        assert stratum.weight_factor == 1.0


def test_without_strata_the_result_is_the_function_s_own_bit_for_bit() -> None:
    generator = np.random.default_rng(3)
    weights = generator.uniform(0.5, 9.0, size=40)
    strata = replicate_strata(None, rows=40)
    within = within_replicates(
        strata,
        lambda stratum: _weighted_rank(weights[stratum.rows] * stratum.weight_factor),
        rows=40,
    )
    assert within.tobytes() == _weighted_rank(weights).tobytes()


@pytest.mark.parametrize("replicates", (2, 4, 8))
def test_the_first_replicate_takes_what_it_takes_alone_at_a_power_of_two(
    replicates: int,
) -> None:
    """Each replicate holds the population at ``1/K`` of its weight, the rows
    interleaved; the first replicate's statistic within strata is the one
    replicate's own, bit for bit, where ``K`` is a power of two."""

    generator = np.random.default_rng(11)
    alone = generator.uniform(0.5, 9.0, size=30)
    labels = np.tile(np.arange(replicates), 30)
    weights = np.repeat(alone, replicates) / replicates
    # The other replicates hold other values, as area-read columns do.
    weights[labels > 0] *= generator.uniform(0.5, 2.0, size=(labels > 0).sum())
    strata = replicate_strata(labels, rows=len(labels))
    within = within_replicates(
        strata,
        lambda stratum: _weighted_rank(weights[stratum.rows] * stratum.weight_factor),
        rows=len(labels),
    )
    assert within[labels == 0].tobytes() == _weighted_rank(alone).tobytes()
    # Over every row at once the first replicate's ranks are not its own.
    pooled = _weighted_rank(weights)
    assert pooled[labels == 0].tobytes() != _weighted_rank(alone).tobytes()


def test_changing_another_replicate_leaves_the_first_alone_at_any_count() -> None:
    generator = np.random.default_rng(5)
    labels = np.tile(np.arange(15), 20)
    weights = generator.uniform(0.5, 9.0, size=len(labels))
    strata = replicate_strata(labels, rows=len(labels))

    def ranks(values: np.ndarray) -> np.ndarray:
        return within_replicates(
            strata,
            lambda stratum: _weighted_rank(
                values[stratum.rows] * stratum.weight_factor
            ),
            rows=len(labels),
        )

    changed = weights.copy()
    changed[labels > 0] *= 3.0
    assert (
        ranks(changed)[labels == 0].tobytes() == ranks(weights)[labels == 0].tobytes()
    )


def test_a_subset_keeps_the_frame_s_replicate_count() -> None:
    labels = np.array([0, 0, 2, 2], dtype=np.int64)
    strata = replicate_strata(labels, rows=4, replicates=3)
    assert [stratum.rows.tolist() for stratum in strata] == [[0, 1], [], [2, 3]]
    assert {stratum.weight_factor for stratum in strata} == {3.0}
    result = within_replicates(
        strata, lambda stratum: stratum.rows * 10 + stratum.replicate, rows=4
    )
    assert result.tolist() == [0, 10, 22, 32]


def test_results_of_more_than_one_column_are_placed_by_row() -> None:
    labels = np.array([1, 0, 1], dtype=np.int64)
    strata = replicate_strata(labels, rows=3)
    result = within_replicates(
        strata,
        lambda stratum: np.column_stack(
            (stratum.rows, np.full(len(stratum.rows), stratum.replicate))
        ),
        rows=3,
    )
    assert result.tolist() == [[0, 1], [1, 0], [2, 1]]


def test_no_rows_take_the_stated_type_or_are_refused() -> None:
    strata = replicate_strata(None, rows=0)
    assert (
        within_replicates(
            strata, lambda stratum: stratum.rows, rows=0, dtype=bool
        ).dtype
        == bool
    )
    with pytest.raises(ValueError, match="no result has a type"):
        within_replicates(strata, lambda stratum: stratum.rows, rows=0)


@pytest.mark.parametrize(
    ("labels", "arguments", "error", "message"),
    (
        (np.zeros(3, dtype=np.int64), {"rows": 4}, ValueError, "align"),
        (np.zeros(3), {"rows": 3}, TypeError, "integers"),
        (np.array([0, -1, 0]), {"rows": 3}, ValueError, "negative"),
        (np.array([0, 2, 0]), {"rows": 3, "replicates": 2}, ValueError, "past"),
        (None, {"rows": 3, "replicates": 2}, ValueError, "one replicate"),
        (np.zeros(0, dtype=np.int64), {"rows": 0}, ValueError, "at least one"),
    ),
)
def test_labels_that_cannot_be_strata_are_refused(
    labels, arguments, error, message
) -> None:
    with pytest.raises(error, match=message):
        replicate_strata(labels, **arguments)


def test_a_result_of_the_wrong_length_or_an_overlap_is_refused() -> None:
    strata = replicate_strata(np.array([0, 1, 0]), rows=3)
    with pytest.raises(ValueError, match="one value per row"):
        within_replicates(strata, lambda stratum: np.zeros(5), rows=3)
    twice = (
        ReplicateStratum(0, np.array([0, 1]), 2.0),
        ReplicateStratum(1, np.array([1, 2]), 2.0),
    )
    with pytest.raises(ValueError, match="more than one"):
        within_replicates(twice, lambda stratum: np.zeros(2), rows=3)
    with pytest.raises(ValueError, match="in no replicate"):
        within_replicates(strata[:1], lambda stratum: np.zeros(2), rows=3)
