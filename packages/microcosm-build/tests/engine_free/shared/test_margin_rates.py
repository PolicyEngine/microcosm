"""Rates from two published margins: the rules, on invented units.

The properties: a rate is a row factor × a column factor, never negative;
the frame's expected events meet each stratum's total as closely as the
raking says; a margin level keeps its own factor only with the minimum of
distinct sources and a published share, so a copy of a unit adds no support;
an ordered row merges with a neighbour and an unordered column joins one
pool; a unit of no weight changes nothing; and the rates scale with the
totals and against the weights. Nothing here names a country.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.margin_rates import fit_margin_rates, rake_table

_TOLERANCE = 1e-10


@st.composite
def _problems(draw, *, stated: bool = False):
    strata = draw(st.integers(1, 3))
    rows = draw(st.integers(1, 5))
    columns = draw(st.integers(1, 4))
    units = draw(st.integers(0, 60))
    codes = st.lists
    share = st.floats(0.01, 1.0)
    cell = share if stated else st.one_of(share, st.just(np.nan))
    return {
        "stratum": np.array(
            draw(codes(st.integers(0, strata - 1), min_size=units, max_size=units)),
            dtype=np.int64,
        ),
        "row": np.array(
            draw(codes(st.integers(0, rows - 1), min_size=units, max_size=units)),
            dtype=np.int64,
        ),
        "column": np.array(
            draw(codes(st.integers(0, columns - 1), min_size=units, max_size=units)),
            dtype=np.int64,
        ),
        "weight": np.array(
            draw(
                codes(
                    st.one_of(st.just(0.0), st.floats(0.5, 50.0)),
                    min_size=units,
                    max_size=units,
                )
            ),
            dtype=float,
        ),
        "source": np.array(
            draw(codes(st.integers(0, 20), min_size=units, max_size=units)),
            dtype=np.int64,
        ),
        "row_shares": np.array(
            draw(
                codes(
                    codes(cell, min_size=rows, max_size=rows),
                    min_size=strata,
                    max_size=strata,
                )
            )
        ),
        "column_shares": np.array(
            draw(
                codes(
                    codes(cell, min_size=columns, max_size=columns),
                    min_size=strata,
                    max_size=strata,
                )
            )
        ),
        "totals": np.array(
            draw(
                codes(
                    st.one_of(st.just(0.0), st.floats(1.0, 1e6)),
                    min_size=strata,
                    max_size=strata,
                )
            )
        ),
        "minimum_sources": draw(st.integers(1, 6)),
    }


def _fit(problem, **changes):
    arguments = {**problem, **changes}
    return fit_margin_rates(
        arguments["stratum"],
        arguments["row"],
        arguments["column"],
        arguments["weight"],
        arguments["source"],
        row_shares=arguments["row_shares"],
        column_shares=arguments["column_shares"],
        totals=arguments["totals"],
        minimum_sources=arguments["minimum_sources"],
        tolerance=_TOLERANCE,
    )


def _sources(problem, mask) -> int:
    return len(np.unique(problem["source"][mask & (problem["weight"] > 0)]))


@settings(max_examples=300, deadline=None)
@given(problem=_problems())
def test_a_level_keeps_its_own_factor_only_with_support(problem) -> None:
    fit = _fit(problem)
    minimum = problem["minimum_sources"]
    rates = fit.rates(problem["stratum"], problem["row"], problem["column"])
    assert np.all(np.isfinite(rates)) and np.all(rates >= 0)
    for index, total in enumerate(problem["totals"]):
        mine = (problem["stratum"] == index) & (problem["weight"] > 0)
        if not mine.any():
            assert fit.without_units[index] == (total > 0)
            assert not fit.row_factors[index].any()
            assert not fit.column_factors[index].any()
            continue
        assert not fit.without_units[index]
        assert fit.below_minimum[index] == (_sources(problem, mine) < minimum)

        # Rows: each segment is a run of neighbours with one factor. It has
        # the sources and a published share, unless it is the only one left.
        segment = fit.row_segments[index]
        firsts = np.unique(segment)
        assert np.all(np.diff(segment) >= 0)
        for first in firsts:
            members = np.flatnonzero(segment == first)
            assert members[0] == first
            assert np.array_equal(members, np.arange(first, first + len(members)))
            assert len(set(fit.row_factors[index][members])) == 1
            assert fit.row_pooled[index][members].all() == (len(members) > 1)
            if len(firsts) > 1:
                assert _sources(problem, mine & np.isin(problem["row"], members)) >= (
                    minimum
                )
                assert not np.isnan(problem["row_shares"][index][members]).all()

        # Columns: one that stands alone has the sources and a published
        # share. The pool has one factor, and the sources where any other
        # column was left to take in.
        pooled = fit.column_pooled[index]
        assert np.array_equal(pooled, fit.column_segments[index] < 0)
        for column in np.flatnonzero(~pooled):
            assert fit.column_segments[index][column] == column
            assert _sources(problem, mine & (problem["column"] == column)) >= minimum
            assert not np.isnan(problem["column_shares"][index][column])
        if pooled.any():
            assert len(set(fit.column_factors[index][pooled])) == 1
            held = _sources(problem, mine & pooled[problem["column"]])
            assert held == 0 or held >= minimum or pooled.all()

        # The expected events meet the total as closely as the raking says.
        expected = float((problem["weight"] * rates)[mine].sum())
        slack = (len(firsts) + 1) * max(fit.gaps[index], _TOLERANCE) * total
        assert abs(expected - total) <= slack + 1e-9 * total


@settings(max_examples=200, deadline=None)
@given(problem=_problems(stated=True))
def test_every_margin_is_met_where_nothing_is_pooled(problem) -> None:
    """With a published share for every level and one source as the minimum,
    a level with a unit stands alone, and where the raking converges the
    expected events by row and by column are the totals at the published
    shares, scaled to add up to one."""

    fit = _fit(problem, minimum_sources=1)
    rates = fit.rates(problem["stratum"], problem["row"], problem["column"])
    events = problem["weight"] * rates
    for index, total in enumerate(problem["totals"]):
        mine = (problem["stratum"] == index) & (problem["weight"] > 0)
        rows, columns = (
            problem["row_shares"].shape[1],
            problem["column_shares"].shape[1],
        )
        occupied_rows = np.bincount(problem["row"][mine], minlength=rows) > 0
        occupied_columns = np.bincount(problem["column"][mine], minlength=columns) > 0
        if not (occupied_rows.all() and occupied_columns.all()):
            continue
        assert not fit.row_pooled[index].any() and not fit.column_pooled[index].any()
        if fit.gaps[index] > _TOLERANCE:
            continue
        for codes, shares in (
            (problem["row"], problem["row_shares"][index]),
            (problem["column"], problem["column_shares"][index]),
        ):
            met = np.bincount(codes[mine], weights=events[mine], minlength=len(shares))
            assert met == pytest.approx(
                total * shares / shares.sum(), rel=1e-6, abs=1e-6 * total
            )


@settings(max_examples=150, deadline=None)
@given(
    problem=_problems(),
    scale=st.floats(0.01, 100.0),
    extra=st.integers(1, 5),
    seed=st.integers(0, 2**16),
)
def test_no_weight_adds_nothing_and_the_rates_scale(
    problem, scale, extra, seed
) -> None:
    fit = _fit(problem)
    strata = len(problem["totals"])
    rows, columns = problem["row_shares"].shape[1], problem["column_shares"].shape[1]

    # Units of no weight, in any cell and from any source, change nothing.
    rng = np.random.default_rng(seed)
    padded = {
        **problem,
        "stratum": np.append(problem["stratum"], rng.integers(0, strata, extra)),
        "row": np.append(problem["row"], rng.integers(0, rows, extra)),
        "column": np.append(problem["column"], rng.integers(0, columns, extra)),
        "weight": np.append(problem["weight"], np.zeros(extra)),
        "source": np.append(problem["source"], rng.integers(100, 200, extra)),
    }
    again = _fit(padded)
    assert np.array_equal(again.row_factors, fit.row_factors)
    assert np.array_equal(again.column_factors, fit.column_factors)
    assert np.array_equal(again.row_segments, fit.row_segments)
    assert np.array_equal(again.column_segments, fit.column_segments)

    # More events give higher rates, and heavier units lower ones; neither
    # changes what is pooled.
    arguments = (problem["stratum"], problem["row"], problem["column"])
    rates = fit.rates(*arguments)
    more = _fit(problem, totals=problem["totals"] * scale)
    heavier = _fit(problem, weight=problem["weight"] * scale)
    for other in (more, heavier):
        assert np.array_equal(other.row_segments, fit.row_segments)
        assert np.array_equal(other.column_segments, fit.column_segments)
    converged = (fit.gaps <= _TOLERANCE)[problem["stratum"]]
    converged &= (more.gaps <= _TOLERANCE)[problem["stratum"]]
    converged &= (heavier.gaps <= _TOLERANCE)[problem["stratum"]]
    assert more.rates(*arguments)[converged] == pytest.approx(
        rates[converged] * scale, rel=1e-6, abs=1e-12
    )
    assert heavier.rates(*arguments)[converged] == pytest.approx(
        rates[converged] / scale, rel=1e-6, abs=1e-12
    )


@settings(max_examples=150, deadline=None)
@given(problem=_problems(), copies=st.integers(2, 4))
def test_a_copy_of_a_unit_adds_no_support(problem, copies) -> None:
    """Each unit split into copies that share its source and its weight: the
    same levels are pooled, and the factors do not move."""

    fit = _fit(problem)
    split = {
        **problem,
        **{
            name: np.repeat(problem[name], copies)
            for name in ("stratum", "row", "column", "source")
        },
        "weight": np.repeat(problem["weight"] / copies, copies),
    }
    again = _fit(split)
    assert np.array_equal(again.row_segments, fit.row_segments)
    assert np.array_equal(again.column_segments, fit.column_segments)
    settled = (fit.gaps <= _TOLERANCE) & (again.gaps <= _TOLERANCE)
    assert again.row_factors[settled] == pytest.approx(
        fit.row_factors[settled], rel=1e-6, abs=1e-12
    )
    assert again.column_factors[settled] == pytest.approx(
        fit.column_factors[settled], rel=1e-6, abs=1e-12
    )


@settings(max_examples=200, deadline=None)
@given(
    seed=st.lists(
        st.lists(st.floats(0.1, 100.0), min_size=3, max_size=3), min_size=2, max_size=4
    ),
    rows=st.lists(st.floats(0.1, 10.0), min_size=4, max_size=4),
    columns=st.lists(st.floats(0.1, 10.0), min_size=3, max_size=3),
)
def test_raking_a_positive_table_meets_both_margins(seed, rows, columns) -> None:
    seed = np.array(seed)
    row_targets = np.array(rows[: len(seed)])
    column_targets = np.array(columns) * row_targets.sum() / sum(columns)
    row_factors, column_factors, sweeps, gap = rake_table(
        seed, row_targets, column_targets, iterations=5000, tolerance=_TOLERANCE
    )
    fitted = seed * row_factors[:, None] * column_factors[None, :]
    assert sweeps >= 1 and gap <= _TOLERANCE
    assert fitted.sum(axis=1) == pytest.approx(row_targets, rel=1e-8)
    assert fitted.sum(axis=0) == pytest.approx(column_targets, rel=1e-8)
    assert np.all(row_factors > 0) and np.all(column_factors > 0)


def _units(cells: dict[tuple[int, int], int]):
    """Units of weight one, each its own source, ``count`` in each (row,
    column) cell of one stratum."""

    row = np.repeat([key[0] for key in cells], list(cells.values()))
    column = np.repeat([key[1] for key in cells], list(cells.values()))
    count = len(row)
    return (
        np.zeros(count, dtype=np.int64),
        row,
        column,
        np.ones(count),
        np.arange(count),
    )


def _rates(fit, *, rows: int = 1, columns: int = 1) -> np.ndarray:
    """The rate of each row of column 0, or of each column of row 0."""

    count = max(rows, columns)
    return fit.rates(
        np.zeros(count, dtype=np.int64),
        np.arange(count) if rows > 1 else np.zeros(count, dtype=np.int64),
        np.arange(count) if columns > 1 else np.zeros(count, dtype=np.int64),
    )


def test_a_row_without_a_published_share_joins_one_neighbour_only() -> None:
    """Three rows with the sources; the publisher states no share for the
    last. It joins the row before it, and the first row keeps its factor."""

    fit = fit_margin_rates(
        *_units({(0, 0): 5, (1, 0): 5, (2, 0): 5}),
        row_shares=np.array([[0.5, 0.5, np.nan]]),
        column_shares=np.array([[1.0]]),
        totals=np.array([10.0]),
        minimum_sources=3,
    )
    assert fit.row_segments.tolist() == [[0, 1, 1]]
    assert fit.row_pooled.tolist() == [[False, True, True]]
    assert _rates(fit, rows=3) == pytest.approx([1.0, 0.5, 0.5])


def test_thin_rows_merge_forward_and_the_last_merges_back() -> None:
    fit = fit_margin_rates(
        *_units({(0, 0): 1, (1, 0): 4, (2, 0): 5, (3, 0): 1}),
        row_shares=np.full((1, 4), 0.25),
        column_shares=np.array([[1.0]]),
        totals=np.array([11.0]),
        minimum_sources=3,
    )
    assert fit.row_segments.tolist() == [[0, 0, 2, 2]]
    # Each segment takes its rows' shares: half the events each.
    assert _rates(fit, rows=4) == pytest.approx([1.1, 1.1, 5.5 / 6, 5.5 / 6])


def test_the_pool_takes_the_least_supported_column_and_the_residual_share() -> None:
    """Column 2 lacks the sources, and the pool takes in column 1, the least
    supported of the others. Column 0 keeps its published share, and the
    pool takes what it leaves of one."""

    fit = fit_margin_rates(
        *_units({(0, 0): 6, (0, 1): 4, (0, 2): 1}),
        row_shares=np.array([[1.0]]),
        column_shares=np.array([[0.6, 0.3, 0.05]]),
        totals=np.array([100.0]),
        minimum_sources=3,
    )
    assert fit.column_segments.tolist() == [[0, -1, -1]]
    assert _rates(fit, columns=3) == pytest.approx([60.0 / 6, 40.0 / 5, 40.0 / 5])


def test_a_pool_without_a_unit_leaves_the_whole_to_the_standing_columns() -> None:
    fit = fit_margin_rates(
        *_units({(0, 0): 4, (0, 1): 4}),
        row_shares=np.array([[1.0]]),
        column_shares=np.array([[0.3, 0.3, np.nan]]),
        totals=np.array([80.0]),
        minimum_sources=3,
    )
    assert fit.column_pooled.tolist() == [[False, False, True]]
    assert _rates(fit, columns=3) == pytest.approx([10.0, 10.0, 0.0])


def test_margins_the_units_cannot_meet_leave_finite_rates_and_a_gap() -> None:
    """Row 0's units are all in column 0, whose share is far below the
    row's: no rates meet both. The factors stay finite and the gap says so."""

    fit = fit_margin_rates(
        *_units({(0, 0): 5, (1, 0): 5, (1, 1): 5}),
        row_shares=np.array([[0.9, 0.1]]),
        column_shares=np.array([[0.2, 0.8]]),
        totals=np.array([100.0]),
        minimum_sources=3,
        iterations=5000,
    )
    assert fit.gaps[0] > 0.1
    rates = fit.rates(np.zeros(4, dtype=int), [0, 0, 1, 1], [0, 1, 0, 1])
    assert np.all(np.isfinite(rates)) and np.all(rates >= 0)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"weight": np.array([1.0, -1.0])}, "Weights"),
        ({"weight": np.array([1.0, np.inf])}, "Weights"),
        ({"row": np.array([0, 2])}, "row code"),
        ({"column": np.array([0, -1])}, "column code"),
        ({"stratum": np.array([0, 1])}, "stratum code"),
        ({"source": np.array([0])}, "sources do not align"),
        ({"row": np.array([0])}, "row codes do not align"),
        ({"minimum_sources": 0}, "positive integer"),
        ({"minimum_sources": 2.0}, "positive integer"),
        ({"totals": np.array([-1.0])}, "totals"),
        ({"row_shares": np.array([[0.5, -0.5]])}, "row share"),
        ({"column_shares": np.array([0.5, 0.5])}, "column shares"),
    ],
)
def test_bad_inputs_are_refused(change, message) -> None:
    problem = {
        "stratum": np.array([0, 0]),
        "row": np.array([0, 1]),
        "column": np.array([0, 1]),
        "weight": np.array([1.0, 1.0]),
        "source": np.array([0, 1]),
        "row_shares": np.array([[0.5, 0.5]]),
        "column_shares": np.array([[0.5, 0.5]]),
        "totals": np.array([1.0]),
        "minimum_sources": 1,
    }
    with pytest.raises(ValueError, match=message):
        _fit(problem, **change)


def test_raking_refuses_a_table_that_does_not_align() -> None:
    with pytest.raises(ValueError, match="rows × columns"):
        rake_table(
            np.ones((2, 2)), np.ones(3), np.ones(2), iterations=5, tolerance=1e-9
        )
    with pytest.raises(ValueError, match="sweep count"):
        rake_table(
            np.ones((2, 2)), np.ones(2), np.ones(2), iterations=0, tolerance=1e-9
        )
