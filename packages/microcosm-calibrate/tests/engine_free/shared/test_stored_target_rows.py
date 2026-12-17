"""Calibration from constraint rows stored before calibration.

The US national release stores the household columns target compilation
writes as float64 sparse rows with int32 indices, one row per column, named by
that column, and calibration finds each target's row by its measure. These
tests hold calibration on those stored rows to the bytes calibration returns
from the household columns themselves: the compiled matrix, the float64
estimates, the skipped targets, the diagnostics and the weights, in the dense,
L0-refit and exact-k modes.

Every comparison calibrates the stored rows on a frame whose target columns
hold *other* values, so a result can only match when it was computed from the
stored rows and not from the frame's columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from microcosm.calibrate import (
    MonetaryBindingIntegrityError,
    StoredTargetRows,
    Target,
    TargetSet,
    build_constraint_matrix,
    build_constraint_matrix_from_rows,
    calibrate,
    calibrate_l0_refit,
    refit_l0_selection,
    target_surface_payload,
)
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights

HOUSEHOLD_SCHEMA = EntitySchema(group_entities=("household",))

#: The household whose ``nan_at_first_household`` value is NaN. The subset
#: tests leave it out, so that target compiles there and is skipped on the pool.
NAN_HOUSEHOLD_POSITION = 0


def _household_frame(
    household_ids: np.ndarray,
    columns: dict[str, np.ndarray],
    weights: np.ndarray,
) -> Frame:
    """One person per household, households in the given id order."""

    household = pd.DataFrame({"household_id": household_ids, **columns})
    person = pd.DataFrame(
        {
            "person_id": np.arange(len(household_ids), dtype=np.int64),
            "person_household_id": household_ids,
        }
    )
    return Frame(
        {"person": person, "household": household},
        HOUSEHOLD_SCHEMA,
        {"household": Weights(values=weights, kind=WeightKind.DESIGN)},
    )


def _target_columns(rng: np.random.Generator, n_households: int) -> dict:
    """Household columns covering what a stored row must reproduce."""

    count = np.ones(n_households)
    income = rng.lognormal(10.0, 1.2, n_households)
    income[rng.random(n_households) < 0.6] = 0.0
    signed = rng.normal(0.0, 5_000.0, n_households)
    signed[rng.random(n_households) < 0.5] = 0.0
    # Negative zeros are zeros: the kernel's np.flatnonzero drops them.
    signed[rng.random(n_households) < 0.1] = -0.0
    rare = np.where(rng.random(n_households) < 0.03, rng.lognormal(12.0, 2.0), 0.0)
    nan_at_first_household = np.where(
        rng.random(n_households) < 0.4, rng.lognormal(8.0, 1.0, n_households), 0.0
    )
    nan_at_first_household[NAN_HOUSEHOLD_POSITION] = np.nan
    infinite_everywhere_it_is_held = np.where(rng.random(n_households) < 0.2, 1.0, 0.0)
    infinite_everywhere_it_is_held[rng.random(n_households) < 0.05] = np.inf
    # Position 1 stays in every subset these tests take.
    infinite_everywhere_it_is_held[1] = np.inf
    return {
        "count": count,
        "income": income,
        "signed": signed,
        "rare": rare,
        "nan_at_first_household": nan_at_first_household,
        "infinite_everywhere_it_is_held": infinite_everywhere_it_is_held,
    }


def _rows_from_columns(
    household_ids: np.ndarray, columns: dict[str, np.ndarray]
) -> StoredTargetRows:
    """Store each column as a float64 row with int32 indices, named by it.

    Zeros are left out exactly as the kernel's ``np.flatnonzero`` leaves them
    out; NaN and infinite values are kept.
    """

    data_parts: list[np.ndarray] = []
    index_parts: list[np.ndarray] = []
    row_offsets = [0]
    for values in columns.values():
        values = np.asarray(values, dtype=np.float64)
        positions = np.flatnonzero(values)
        data_parts.append(values[positions])
        index_parts.append(positions.astype(np.int32))
        row_offsets.append(row_offsets[-1] + len(positions))
    matrix = sparse.csr_array(
        (
            np.concatenate(data_parts),
            np.concatenate(index_parts),
            np.asarray(row_offsets, dtype=np.int32),
        ),
        shape=(len(columns), len(household_ids)),
    )
    return StoredTargetRows(
        matrix=matrix,
        record_ids=np.asarray(household_ids),
        row_names=tuple(columns),
    )


def _pool(
    n_households: int = 240, seed: int = 0
) -> tuple[Frame, Frame, TargetSet, StoredTargetRows]:
    """The column frame, a frame whose target columns differ, targets, rows.

    Household ids are ascending, as a frame requires, and spaced apart, so an id
    is never a household's position. The rows also hold a helper column no
    target measures, stored first, as target compilation stores its helper
    columns, so the targets' rows are not the stored rows in stored order.
    """

    rng = np.random.default_rng(seed)
    household_ids = np.arange(n_households, dtype=np.int64) * 7 + 1_000
    weights = rng.lognormal(6.0, 0.4, n_households)
    columns = _target_columns(rng, n_households)
    other_columns = {name: rng.lognormal(3.0, 1.0, n_households) for name in columns}
    targets = TargetSet(
        tuple(
            Target(
                name=name,
                entity="household",
                measure=name,
                value=_shifted_total(values, weights),
            )
            for name, values in columns.items()
        )
    )
    column_frame = _household_frame(household_ids, columns, weights)
    other_frame = _household_frame(household_ids, other_columns, weights)
    helper = np.where(rng.random(n_households) < 0.5, 1.0, 0.0)
    rows = _rows_from_columns(household_ids, {"helper_column": helper, **columns})
    return column_frame, other_frame, targets, rows


def _shifted_total(values: np.ndarray, weights: np.ndarray) -> float:
    """A target 7% above the weighted total of the finite values."""

    finite_values = np.where(np.isfinite(values), values, 0.0)
    total = float(finite_values @ weights) * 1.07
    return total if total != 0.0 else 1.0


def _sparse_pool(
    n_households: int, n_targets: int, seed: int
) -> tuple[Frame, Frame, TargetSet, StoredTargetRows, np.ndarray]:
    """Many sparse targets of very different sizes, as the national rows are."""

    rng = np.random.default_rng(seed)
    household_ids = np.arange(n_households, dtype=np.int64) * 3 + 17
    weights = rng.lognormal(5.0, 1.5, n_households)
    columns = {}
    for index in range(n_targets):
        held = rng.random(n_households) < rng.uniform(0.001, 0.05)
        magnitude = 10.0 ** rng.uniform(-2, 7)
        values = rng.lognormal(0.0, 2.0, n_households) * magnitude
        values *= np.where(rng.random(n_households) < 0.3, -1.0, 1.0)
        columns[f"measure_{index}"] = np.where(held, values, 0.0)
    targets = TargetSet(
        tuple(
            Target(
                name=name,
                entity="household",
                measure=name,
                value=_shifted_total(values, weights),
            )
            for name, values in columns.items()
        )
    )
    column_frame = _household_frame(household_ids, columns, weights)
    other_frame = _household_frame(
        household_ids, {name: np.ones(n_households) for name in columns}, weights
    )
    rows = _rows_from_columns(household_ids, columns)
    return column_frame, other_frame, targets, rows, weights


def _assert_same_bytes(actual: np.ndarray, expected: np.ndarray) -> None:
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def _assert_same_problem(actual, expected) -> None:
    """Two compiled problems hold the same rows, entries and targets."""

    assert actual.names == expected.names
    assert actual.targets == expected.targets
    _assert_same_bytes(actual.target_vector, expected.target_vector)
    _assert_same_bytes(actual.initial_weights.values, expected.initial_weights.values)
    assert actual.matrix.shape == expected.matrix.shape
    _assert_same_bytes(actual.matrix.data, expected.matrix.data)
    np.testing.assert_array_equal(actual.matrix.indices, expected.matrix.indices)
    np.testing.assert_array_equal(actual.matrix.indptr, expected.matrix.indptr)
    assert [(skip.target.key, skip.reason) for skip in actual.skipped] == [
        (skip.target.key, skip.reason) for skip in expected.skipped
    ]


def _assert_same_result(actual, expected) -> None:
    """Two calibration results returned the same bytes."""

    _assert_same_problem(actual.problem, expected.problem)
    _assert_same_bytes(actual.weights, expected.weights)
    _assert_same_bytes(actual.initial_weights, expected.initial_weights)
    _assert_same_bytes(actual.loss_trajectory, expected.loss_trajectory)
    assert actual.diagnostics == expected.diagnostics
    assert actual.final_loss == expected.final_loss
    assert target_surface_payload(actual) == target_surface_payload(expected)


def _subset_mask(frame: Frame, keep_every: int = 3) -> np.ndarray:
    """A person mask that drops the NaN household and keeps every third one."""

    positions = np.arange(frame.n("household"))
    mask = (positions % keep_every) != 0
    mask[NAN_HOUSEHOLD_POSITION] = False
    return mask


def test_rows_compile_to_the_kernels_own_matrix_on_the_whole_pool() -> None:
    column_frame, other_frame, targets, rows = _pool()

    from_rows = build_constraint_matrix_from_rows(other_frame, targets, rows)
    from_columns = build_constraint_matrix(column_frame, targets)

    _assert_same_problem(from_rows, from_columns)
    # The rows holding NaN and infinite values are skipped, as the kernel skips
    # them, with the kernel's reason.
    assert [skip.target.name for skip in from_rows.skipped] == [
        "nan_at_first_household",
        "infinite_everywhere_it_is_held",
    ]
    # The stored int32 indices reach the problem unwidened.
    assert from_rows.matrix.indices.dtype == np.int32
    assert from_rows.matrix.indptr.dtype == np.int32


def test_rows_follow_a_household_subset_by_household_id() -> None:
    column_frame, other_frame, targets, rows = _pool()
    mask = _subset_mask(column_frame)

    from_rows = build_constraint_matrix_from_rows(
        other_frame.select(mask), targets, rows
    )
    from_columns = build_constraint_matrix(column_frame.select(mask), targets)

    _assert_same_problem(from_rows, from_columns)
    # The subset leaves out the one household whose value is NaN, so that
    # target compiles there although the whole pool skips it.
    assert "nan_at_first_household@0" in from_rows.names
    assert [skip.target.name for skip in from_rows.skipped] == [
        "infinite_everywhere_it_is_held"
    ]


def test_rows_stored_in_another_household_order_follow_household_id() -> None:
    column_frame, other_frame, targets, _ = _pool()
    household = column_frame.table("household")
    household_ids = household["household_id"].to_numpy()
    reversed_columns = {
        target.measure: household[target.measure].to_numpy()[::-1] for target in targets
    }
    reversed_rows = _rows_from_columns(household_ids[::-1], reversed_columns)
    mask = _subset_mask(column_frame)

    whole_pool = build_constraint_matrix_from_rows(other_frame, targets, reversed_rows)
    subset = build_constraint_matrix_from_rows(
        other_frame.select(mask), targets, reversed_rows
    )

    _assert_same_problem(whole_pool, build_constraint_matrix(column_frame, targets))
    _assert_same_problem(
        subset, build_constraint_matrix(column_frame.select(mask), targets)
    )


def test_float64_estimates_from_int32_rows_equal_the_kernels_own_matrix() -> None:
    column_frame, other_frame, targets, rows, weights = _sparse_pool(
        n_households=5_000, n_targets=60, seed=11
    )
    rng = np.random.default_rng(12)
    n_households = len(weights)

    from_rows = build_constraint_matrix_from_rows(other_frame, targets, rows)
    from_columns = build_constraint_matrix(column_frame, targets)

    assert from_rows.matrix.indices.dtype == np.int32
    assert from_columns.matrix.indices.dtype == np.int64
    for weight_vector in (
        weights,
        rng.lognormal(5.0, 2.5, n_households),
        np.zeros(n_households),
    ):
        _assert_same_bytes(
            from_rows.estimates(weight_vector), from_columns.estimates(weight_vector)
        )


def _with_household_column(frame: Frame, name: str, values: np.ndarray) -> Frame:
    household = frame.table("household")
    columns = {
        column: household[column].to_numpy()
        for column in household.columns
        if column != "household_id"
    }
    return _household_frame(
        household["household_id"].to_numpy(),
        {**columns, name: values},
        frame.resolve_weights("household").values,
    )


def _frame_only_column(frame: Frame) -> np.ndarray:
    return frame.table("household")["frame_only"].to_numpy(dtype=np.float64) * 2.0


def test_targets_whose_measure_has_no_stored_row_compile_from_the_frame() -> None:
    column_frame, other_frame, targets, rows = _pool()
    frame_only = np.where(np.arange(column_frame.n("household")) % 4 == 0, 3.5, 0.0)
    column_frame = _with_household_column(column_frame, "frame_only", frame_only)
    other_frame = _with_household_column(other_frame, "frame_only", frame_only)
    mixed = TargetSet(
        (
            tuple(targets)[0],
            Target(
                name="frame_only", entity="household", measure="frame_only", value=9.0
            ),
            tuple(targets)[1],
            Target(
                name="by_function",
                entity="household",
                measure=_frame_only_column,
                value=4.0,
            ),
            Target(name="nowhere", entity="household", measure="nowhere", value=1.0),
        )
    )
    mask = _subset_mask(column_frame)

    whole_pool = build_constraint_matrix_from_rows(other_frame, mixed, rows)
    subset = build_constraint_matrix_from_rows(other_frame.select(mask), mixed, rows)

    # A column of the frame, a function of the frame, and a column neither the
    # rows nor the frame hold are compiled, or skipped, as the kernel does.
    _assert_same_problem(whole_pool, build_constraint_matrix(column_frame, mixed))
    _assert_same_problem(
        subset, build_constraint_matrix(column_frame.select(mask), mixed)
    )
    assert whole_pool.names == (
        "count@0",
        "frame_only@0",
        "income@0",
        "by_function@0",
    )
    assert [skip.target.name for skip in whole_pool.skipped] == ["nowhere"]


def test_targets_that_share_a_measure_read_its_one_stored_row() -> None:
    column_frame, other_frame, targets, rows = _pool()
    sharing = TargetSet(
        (
            *targets,
            Target(
                name="income_again", entity="household", measure="income", value=2.0
            ),
            Target(
                name="income", entity="household", measure="income", value=3.0, period=1
            ),
        )
    )

    from_rows = build_constraint_matrix_from_rows(other_frame, sharing, rows)

    _assert_same_problem(from_rows, build_constraint_matrix(column_frame, sharing))
    assert from_rows.names[-2:] == ("income_again@0", "income@1")


def test_rows_stored_for_exactly_the_targets_in_order_are_the_problems_matrix() -> None:
    column_frame, other_frame, targets, _ = _pool()
    finite_targets = TargetSet(
        tuple(
            target for target in targets if target.name in ("count", "income", "rare")
        )
    )
    household = column_frame.table("household")
    rows = _rows_from_columns(
        household["household_id"].to_numpy(),
        {
            target.measure: household[target.measure].to_numpy()
            for target in finite_targets
        },
    )

    problem = build_constraint_matrix_from_rows(other_frame, finite_targets, rows)

    # No second matrix is built when the stored rows are the problem's rows.
    assert problem.matrix is rows.matrix
    _assert_same_problem(problem, build_constraint_matrix(column_frame, finite_targets))


def test_rows_holding_explicit_zeros_compile_without_them() -> None:
    column_frame, other_frame, targets, _ = _pool()
    finite_targets = TargetSet(
        tuple(
            target
            for target in targets
            if target.name in ("count", "income", "signed", "rare")
        )
    )
    household = column_frame.table("household")
    columns = {
        target.measure: household[target.measure].to_numpy(dtype=np.float64)
        for target in finite_targets
    }
    n_households = len(household)
    # Every household's entry is stored, its 0.0 and -0.0 values included.
    every_entry = sparse.csr_array(
        (
            np.concatenate(list(columns.values())),
            np.tile(np.arange(n_households, dtype=np.int32), len(columns)),
            np.arange(len(columns) + 1, dtype=np.int32) * n_households,
        ),
        shape=(len(columns), n_households),
    )
    rows = StoredTargetRows(
        matrix=every_entry,
        record_ids=household["household_id"].to_numpy(),
        row_names=tuple(columns),
    )
    assert bool((rows.matrix.data == 0.0).any())

    problem = build_constraint_matrix_from_rows(other_frame, finite_targets, rows)

    # The rows are the targets' rows in order, but the problem leaves their
    # zeros out, as the column compile does, so it gets a matrix of its own.
    assert problem.matrix is not rows.matrix
    _assert_same_problem(problem, build_constraint_matrix(column_frame, finite_targets))


def test_rows_with_int64_indices_compile_to_the_same_problem() -> None:
    column_frame, other_frame, targets, rows = _pool()
    wide = sparse.csr_array(
        (rows.matrix.data, rows.matrix.indices, rows.matrix.indptr),
        shape=rows.matrix.shape,
    )
    wide.indices = rows.matrix.indices.astype(np.int64)
    wide.indptr = rows.matrix.indptr.astype(np.int64)
    wide_rows = StoredTargetRows(
        matrix=wide, record_ids=rows.record_ids, row_names=rows.row_names
    )
    mask = _subset_mask(column_frame)

    whole_pool = build_constraint_matrix_from_rows(other_frame, targets, wide_rows)
    subset = build_constraint_matrix_from_rows(
        other_frame.select(mask), targets, wide_rows
    )

    _assert_same_problem(whole_pool, build_constraint_matrix(column_frame, targets))
    _assert_same_problem(
        subset, build_constraint_matrix(column_frame.select(mask), targets)
    )
    # The stored index width is kept.
    assert whole_pool.matrix.indices.dtype == np.int64
    assert subset.matrix.indices.dtype == np.int64


def test_rows_refuse_a_frame_household_they_do_not_hold() -> None:
    _, other_frame, targets, rows = _pool()
    household_ids = other_frame.table("household")["household_id"].to_numpy().copy()
    # Ids stay ascending, as a frame requires.
    household_ids[-1] = 999_999_999
    unknown = _household_frame(
        household_ids,
        {"count": np.ones(len(household_ids))},
        other_frame.resolve_weights("household").values,
    )

    with pytest.raises(ValueError, match="999999999"):
        build_constraint_matrix_from_rows(unknown, targets, rows)


def test_rows_with_no_records_refuse_every_frame_household() -> None:
    _, other_frame, targets, _ = _pool()
    no_records = StoredTargetRows(
        matrix=sparse.csr_array((1, 0)),
        record_ids=np.asarray([], dtype=np.int64),
        row_names=("count",),
    )

    # The documented refusal, not an IndexError from looking an id up among
    # no records.
    with pytest.raises((ValueError, IndexError)) as refusal:
        build_constraint_matrix_from_rows(other_frame, targets, no_records)
    assert refusal.type is ValueError
    assert "hold no column for" in str(refusal.value)


@pytest.mark.parametrize(
    ("target", "error", "message"),
    (
        (
            Target(
                name="count",
                entity="household",
                measure="count",
                filter="income",
                value=1.0,
            ),
            ValueError,
            "has a filter",
        ),
        (
            Target(name="count", entity="person", measure="count", value=1.0),
            ValueError,
            "is measured on 'person'",
        ),
        (
            Target(
                name="count",
                entity="household",
                measure="count",
                value=1.0,
                metadata={"monetary_target_role": "reference"},
            ),
            MonetaryBindingIntegrityError,
            "cannot carry a monetary binding",
        ),
    ),
)
def test_rows_refuse_a_target_they_cannot_compile_as_stored(
    target: Target, error: type[Exception], message: str
) -> None:
    _, other_frame, _, rows = _pool()

    with pytest.raises(error, match=message):
        build_constraint_matrix_from_rows(other_frame, TargetSet((target,)), rows)


def test_rows_refuse_a_weight_entity_other_than_their_own() -> None:
    _, other_frame, targets, rows = _pool()

    with pytest.raises(ValueError, match="rows hold 'household' records"):
        build_constraint_matrix_from_rows(
            other_frame, targets, rows, weight_entity="person"
        )


def _valid_parts() -> dict:
    matrix = sparse.csr_array(
        (
            np.asarray([1.0, 2.0, 3.0]),
            np.asarray([0, 2, 1], dtype=np.int32),
            np.asarray([0, 2, 3], dtype=np.int32),
        ),
        shape=(2, 3),
    )
    return {
        "matrix": matrix,
        "record_ids": np.asarray([10, 20, 30]),
        "row_names": ("first", "second"),
    }


def _valid_matrix_with_indices(indices: list[int]) -> sparse.csr_array:
    """``_valid_parts``'s matrix with other column indices, kept as given."""

    return sparse.csr_array(
        (
            np.asarray([1.0, 2.0, 3.0]),
            np.asarray(indices, dtype=np.int32),
            np.asarray([0, 2, 3], dtype=np.int32),
        ),
        shape=(2, 3),
    )


def test_stored_rows_accept_well_formed_rows() -> None:
    rows = StoredTargetRows(**_valid_parts())

    assert rows.weight_entity == "household"
    assert rows.matrix.shape == (2, 3)


@pytest.mark.parametrize(
    ("change", "error", "message"),
    (
        (
            {"matrix": sparse.csr_array(np.ones((2, 3), dtype=np.float32))},
            ValueError,
            "float64",
        ),
        (
            {"matrix": sparse.coo_array(np.ones((2, 3)))},
            TypeError,
            "CSR",
        ),
        ({"record_ids": np.asarray([10, 20])}, ValueError, "record_ids"),
        ({"record_ids": np.asarray([10, 20, 10])}, ValueError, "unique"),
        ({"row_names": ("first",)}, ValueError, "row_names"),
        ({"row_names": ("first", "first")}, ValueError, "unique"),
        ({"row_names": ("first", 2)}, TypeError, "row_names"),
        (
            {"matrix": sparse.csr_matrix(np.ones((2, 3)))},
            TypeError,
            "csr_array",
        ),
        # scipy keeps both as given; the first is even in canonical format.
        (
            {"matrix": _valid_matrix_with_indices([0, 3, 1])},
            ValueError,
            "column indices must lie",
        ),
        (
            {"matrix": _valid_matrix_with_indices([-1, 2, 1])},
            ValueError,
            "column indices must lie",
        ),
    ),
)
def test_stored_rows_refuse_malformed_rows(change, error, message) -> None:
    parts = {**_valid_parts(), **change}

    with pytest.raises(error, match=message):
        StoredTargetRows(**parts)


def test_stored_rows_refuse_unsorted_or_repeated_column_indices() -> None:
    unsorted = sparse.csr_array(
        (
            np.asarray([1.0, 2.0, 3.0]),
            np.asarray([2, 0, 1], dtype=np.int32),
            np.asarray([0, 2, 3], dtype=np.int32),
        ),
        shape=(2, 3),
    )

    with pytest.raises(ValueError, match="sorted"):
        StoredTargetRows(**{**_valid_parts(), "matrix": unsorted})


def _valid_matrix_with_offsets(offsets: list[int]) -> sparse.csr_array:
    """``_valid_parts``'s matrix with its row offsets replaced once scipy built it.

    scipy checks a matrix's offsets only while it builds the matrix, so these
    offsets reach the stored rows as given.
    """

    matrix = _valid_parts()["matrix"]
    matrix.indptr = np.asarray(offsets, dtype=np.int32)
    return matrix


@pytest.mark.parametrize(
    ("matrix", "message"),
    (
        (_valid_matrix_with_offsets([1, 2, 3]), "start at 0"),
        (_valid_matrix_with_offsets([0, 2, 2]), "end at the number of stored"),
        (_valid_matrix_with_offsets([0, 4, 3]), "never decrease"),
        # scipy builds this one from these arrays without an error.
        (
            sparse.csr_array(
                (
                    np.ones(3),
                    np.asarray([1, 0, 1], dtype=np.int32),
                    np.asarray([0, 2, 1, 3], dtype=np.int32),
                ),
                shape=(3, 3),
            ),
            "never decrease",
        ),
    ),
    ids=[
        "offsets from 1",
        "offsets short of the values",
        "a decreasing offset",
        "a decreasing offset scipy accepts",
    ],
)
def test_stored_rows_refuse_row_offsets_that_do_not_cover_the_values(
    matrix, message
) -> None:
    row_names = tuple(f"row_{position}" for position in range(matrix.shape[0]))

    with pytest.raises(ValueError, match=message):
        StoredTargetRows(
            matrix=matrix, record_ids=np.asarray([10, 20, 30]), row_names=row_names
        )


def test_stored_rows_find_each_row_by_its_name() -> None:
    rows = StoredTargetRows(**_valid_parts())

    assert "first" in rows
    assert "second" in rows
    assert "third" not in rows
    first_indices, first_values = rows.row("first")
    np.testing.assert_array_equal(first_indices, [0, 2])
    np.testing.assert_array_equal(first_values, [1.0, 2.0])
    assert first_indices.dtype == np.int32
    second_indices, second_values = rows.row("second")
    np.testing.assert_array_equal(second_indices, [1])
    np.testing.assert_array_equal(second_values, [3.0])
    with pytest.raises(KeyError, match="third"):
        rows.row("third")


def test_calibrate_on_rows_returns_the_column_calibration_bytes() -> None:
    column_frame, other_frame, targets, rows = _pool(n_households=300)
    options = {
        "epochs": 40,
        "learning_rate": 0.05,
        "max_weight_ratio": 20.0,
        "mass": "conserve",
        "seed": 3,
        "l2_lambda": 1e-4,
    }

    from_rows = calibrate(other_frame, targets, target_rows=rows, **options)
    from_columns = calibrate(column_frame, targets, **options)

    _assert_same_result(from_rows, from_columns)


def test_calibrate_on_rows_uses_the_sparse_solver_path_unchanged() -> None:
    # From a million cells at a density of at most 25%, the solver converts the
    # matrix to a torch sparse tensor, casting its indices to int64 whatever
    # their stored width.
    column_frame, other_frame, targets, rows, _ = _sparse_pool(
        n_households=30_000, n_targets=40, seed=5
    )
    options = {"epochs": 6, "mass": "conserve", "seed": 1, "max_weight_ratio": 10.0}

    from_rows = calibrate(other_frame, targets, target_rows=rows, **options)
    from_columns = calibrate(column_frame, targets, **options)

    assert from_rows.options["matrix_format"] == "sparse_csr"
    _assert_same_result(from_rows, from_columns)


def test_calibrate_l0_refit_on_rows_returns_the_column_calibration_bytes() -> None:
    column_frame, other_frame, targets, rows = _pool(n_households=200, seed=2)
    options = {
        "epochs": 250,
        "refit_epochs": 60,
        "seed": 0,
        "target_records": 80,
        "mass": "conserve",
    }

    from_rows = calibrate_l0_refit(other_frame, targets, target_rows=rows, **options)
    from_columns = calibrate_l0_refit(column_frame, targets, **options)

    np.testing.assert_array_equal(
        from_rows.selected_entity_ids, from_columns.selected_entity_ids
    )
    assert from_rows.frame.n("household") < column_frame.n("household")
    _assert_same_result(from_rows.selection, from_columns.selection)
    _assert_same_result(from_rows.refit, from_columns.refit)


def test_exact_k_refit_on_rows_returns_the_column_calibration_bytes() -> None:
    column_frame, other_frame, targets, rows = _pool(n_households=150, seed=4)
    selection_options = {
        "epochs": 30,
        "seed": 0,
        "l0_lambda": 1e-3,
        "mass": "conserve",
    }
    selection_from_rows = calibrate(
        other_frame, targets, target_rows=rows, **selection_options
    )
    selection_from_columns = calibrate(column_frame, targets, **selection_options)
    _assert_same_result(selection_from_rows, selection_from_columns)
    # The exact-k support leaves out the household whose value is NaN.
    support = np.flatnonzero(_subset_mask(column_frame))
    refit_options = {
        "support": support,
        "k": len(support),
        "support_inclusion_probabilities": np.full(len(support), 0.6),
        "epochs": 30,
        "seed": 1,
        "mass": "conserve",
    }

    from_rows = refit_l0_selection(
        other_frame,
        targets,
        selection_from_rows,
        target_rows=rows,
        **refit_options,
    )
    from_columns = refit_l0_selection(
        column_frame, targets, selection_from_columns, **refit_options
    )

    assert "nan_at_first_household@0" in from_rows.problem.names
    assert "nan_at_first_household@0" not in from_rows.selection.problem.names
    _assert_same_result(from_rows.refit, from_columns.refit)
