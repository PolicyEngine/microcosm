"""Household measure columns stored as float64 sparse rows while they are computed.

Each stored row must be its column without its zeros, read as the calibration
kernel reads a measure column: float64 values, int32 column indices and row
offsets, indices ascending within each row, NaN and infinite values kept, and
+0.0 and -0.0 left out. The rows are :class:`StoredTargetRows` of households.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from microcosm.calibrate import StoredTargetRows, TargetSpec
from microcosm.calibrate import target_rows as target_rows_module
from microcosm.calibrate.target_rows import (
    ROW_INDEX_DTYPE,
    ROW_VALUE_DTYPE,
    TargetRowAssembler,
    constraint_matrix_for_targets,
    household_values,
    target_rows_from_household_columns,
)
from test_support.microcosm_calibrate.target_rows import (
    COLUMNS,
    HOUSEHOLD_IDS,
    assembled_rows,
    assert_rows_are_columns_without_zeros,
    float_bits,
    row_arrays,
    rows_equal,
    rows_of_people,
)

BATCH_BOUNDS = {
    "one batch": ((0, 7),),
    "two batches": ((0, 3), (3, 7)),
    "one household per batch": tuple((start, start + 1) for start in range(7)),
    "uneven batches": ((0, 2), (2, 6), (6, 7)),
}


def _spec(name, *, measure=None, entity="household", filter=None) -> TargetSpec:
    return TargetSpec(
        name=name,
        entity=entity,
        measure=measure or name,
        value=1.0,
        source="fixture",
        filter=filter,
    )


def test_the_row_types_are_float64_values_and_int32_positions() -> None:
    assert ROW_VALUE_DTYPE == np.dtype(np.float64)
    assert ROW_INDEX_DTYPE == np.dtype(np.int32)


def test_finished_rows_are_stored_target_rows_of_households() -> None:
    rows = assembled_rows().finish()

    assert isinstance(rows, StoredTargetRows)
    assert rows.weight_entity == "household"
    np.testing.assert_array_equal(rows.record_ids, HOUSEHOLD_IDS)


@pytest.mark.parametrize("batch_bounds", BATCH_BOUNDS.values(), ids=BATCH_BOUNDS)
def test_rows_built_batch_by_batch_are_each_column_without_its_zeros(
    batch_bounds,
) -> None:
    rows = assembled_rows(batch_bounds=batch_bounds).finish()

    assert_rows_are_columns_without_zeros(rows, COLUMNS)
    np.testing.assert_array_equal(rows.record_ids, HOUSEHOLD_IDS)
    assert rows.matrix.shape == (len(COLUMNS), len(HOUSEHOLD_IDS))


@pytest.mark.parametrize("batch_bounds", BATCH_BOUNDS.values(), ids=BATCH_BOUNDS)
def test_rows_are_float64_with_int32_indices_ascending_within_each_row(
    batch_bounds,
) -> None:
    rows = assembled_rows(batch_bounds=batch_bounds).finish()

    assert rows.matrix.shape == (len(COLUMNS), len(HOUSEHOLD_IDS))
    assert isinstance(rows.matrix, sparse.csr_array)
    assert rows.matrix.data.dtype == np.float64
    assert rows.matrix.indices.dtype == np.int32
    assert rows.matrix.indptr.dtype == np.int32
    for position in range(len(rows.row_names)):
        indices, _ = row_arrays(rows, position)
        assert (np.diff(indices) > 0).all(), rows.row_names[position]


def test_nan_and_infinite_values_are_stored_and_zeros_of_either_sign_are_not() -> None:
    rows = assembled_rows(batch_bounds=((0, 4), (4, 7))).finish()

    nan_indices, nan_values = rows.row("returns_with_nan")
    np.testing.assert_array_equal(nan_indices, [1, 2, 5])
    assert np.isnan(nan_values[0])
    np.testing.assert_array_equal(nan_values[1:], [1.0, 1.0])

    infinite_indices, infinite_values = rows.row("infinite_values")
    np.testing.assert_array_equal(infinite_indices, [0, 3, 4])
    np.testing.assert_array_equal(infinite_values, [np.inf, -np.inf, 2.0])

    agi_indices, _ = rows.row("agi_amount")
    np.testing.assert_array_equal(agi_indices, [0, 2, 4, 6])
    zero_indices, zero_values = rows.row("all_zero")
    assert len(zero_indices) == 0 and len(zero_values) == 0


def test_whole_rows_follow_the_batch_rows_in_the_order_added() -> None:
    assembler = assembled_rows(batch_bounds=((0, 3), (3, 7)))
    second_reform = np.asarray([0.0, 4.0, 0.0, 0.0, -1.0, 0.0, 0.0])
    first_reform = np.asarray([2.0, 0.0, np.nan, 0.0, 0.0, 0.0, -0.0])
    assembler.add_row("jct_second", second_reform)
    assembler.add_row("jct_first", first_reform)
    rows = assembler.finish()

    assert_rows_are_columns_without_zeros(
        rows, {**COLUMNS, "jct_second": second_reform, "jct_first": first_reform}
    )


def test_whole_rows_alone_need_no_batches() -> None:
    assembler = TargetRowAssembler(HOUSEHOLD_IDS)
    assembler.add_row("jct_only", COLUMNS["agi_amount"])
    rows = assembler.finish()

    assert_rows_are_columns_without_zeros(rows, {"jct_only": COLUMNS["agi_amount"]})


def _pool_column(batches: list[np.ndarray]) -> np.ndarray:
    """A pool-length column written batch by batch as target compilation
    writes it today: the first batch's type, promoted by ``np.result_type``
    when a later batch's type differs."""

    pool = None
    start = 0
    for values in batches:
        if pool is None:
            pool = np.empty(sum(len(batch) for batch in batches), dtype=values.dtype)
        elif pool.dtype != values.dtype:
            pool = pool.astype(np.result_type(pool, values))
        pool[start : start + len(values)] = values
        start += len(values)
    return pool


@pytest.mark.parametrize(
    "batches",
    [
        [
            np.asarray([2**53 + 1, 0, -3], dtype=np.int64),
            np.asarray([0.1, 0.0, -0.0, 5.5], dtype=np.float32),
        ],
        [
            np.asarray([True, False, True], dtype=bool),
            np.asarray([0.25, 0.0, 1.0, 0.0], dtype=np.float32),
        ],
        [
            np.asarray([1, 0, 7], dtype=np.int32),
            np.asarray([0.0, 3.0, np.nan, 0.5], dtype=np.float64),
        ],
        [
            np.asarray([0.1, 0.0, 2.0], dtype=np.float32),
            np.asarray([0, 9, 0, 1], dtype=np.int64),
        ],
    ],
    ids=[
        "int64 then float32",
        "bool then float32",
        "int32 then float64",
        "float32 then int64",
    ],
)
def test_mixed_value_types_across_batches_match_the_pool_column_they_replace(
    batches,
) -> None:
    assembler = TargetRowAssembler(HOUSEHOLD_IDS)
    assembler.add_batch(np.arange(0, 3), {"mixed": batches[0]})
    assembler.add_batch(np.arange(3, 7), {"mixed": batches[1]})
    rows = assembler.finish()

    assert_rows_are_columns_without_zeros(rows, {"mixed": _pool_column(batches)})


def test_a_batch_that_skips_households_is_refused() -> None:
    assembler = TargetRowAssembler(HOUSEHOLD_IDS)
    assembler.add_batch(np.arange(0, 2), {"agi_amount": COLUMNS["agi_amount"][0:2]})
    with pytest.raises(ValueError, match="in order"):
        assembler.add_batch(np.arange(3, 7), {"agi_amount": COLUMNS["agi_amount"][3:7]})


def test_a_batch_out_of_household_order_is_refused() -> None:
    assembler = TargetRowAssembler(HOUSEHOLD_IDS)
    with pytest.raises(ValueError, match="in order"):
        assembler.add_batch(np.arange(3, 7), {"agi_amount": COLUMNS["agi_amount"][3:7]})


def test_a_batch_beyond_the_last_household_is_refused() -> None:
    assembler = TargetRowAssembler(HOUSEHOLD_IDS)
    with pytest.raises(ValueError, match="more households"):
        assembler.add_batch(np.arange(0, 8), {"agi_amount": np.ones(8)})


@pytest.mark.parametrize(
    "second_batch_names",
    [("returns_with_nan", "agi_amount"), ("agi_amount",), ("agi_amount", "other")],
    ids=["reordered", "missing column", "renamed column"],
)
def test_a_batch_with_other_columns_than_the_first_is_refused(
    second_batch_names,
) -> None:
    assembler = TargetRowAssembler(HOUSEHOLD_IDS)
    assembler.add_batch(
        np.arange(0, 3),
        {name: COLUMNS[name][0:3] for name in ("agi_amount", "returns_with_nan")},
    )
    with pytest.raises(ValueError, match="same columns"):
        assembler.add_batch(
            np.arange(3, 7), {name: np.ones(4) for name in second_batch_names}
        )


def test_a_column_of_another_length_than_its_batch_is_refused() -> None:
    assembler = TargetRowAssembler(HOUSEHOLD_IDS)
    with pytest.raises(ValueError, match="shape"):
        assembler.add_batch(np.arange(0, 3), {"agi_amount": np.ones(4)})


def test_a_whole_row_of_another_length_than_the_households_is_refused() -> None:
    assembler = TargetRowAssembler(HOUSEHOLD_IDS)
    with pytest.raises(ValueError, match="shape"):
        assembler.add_row("jct_short", np.ones(6))


def test_a_batch_after_a_whole_row_is_refused() -> None:
    assembler = TargetRowAssembler(HOUSEHOLD_IDS)
    assembler.add_batch(np.arange(0, 3), {"agi_amount": COLUMNS["agi_amount"][0:3]})
    assembler.add_row("jct_reform", COLUMNS["agi_amount"])
    with pytest.raises(ValueError, match="before the whole rows"):
        assembler.add_batch(np.arange(3, 7), {"agi_amount": COLUMNS["agi_amount"][3:7]})


def test_rows_whose_batches_miss_households_are_refused() -> None:
    assembler = assembled_rows(batch_bounds=((0, 3), (3, 6)))
    with pytest.raises(ValueError, match="covered 6 of 7 households"):
        assembler.finish()


def test_a_name_stored_twice_is_refused() -> None:
    assembler = assembled_rows()
    assembler.add_row("agi_amount", COLUMNS["agi_amount"])
    with pytest.raises(ValueError, match="row_names must be unique"):
        assembler.finish()


def test_a_household_id_held_twice_is_refused() -> None:
    assembler = TargetRowAssembler(np.asarray([101, 102, 101], dtype=np.int64))
    assembler.add_row("agi_amount", np.asarray([1.0, 0.0, 2.0]))
    with pytest.raises(ValueError, match="record_ids must be unique"):
        assembler.finish()


def test_finished_rows_take_nothing_more() -> None:
    assembler = assembled_rows()
    assembler.finish()
    with pytest.raises(RuntimeError, match="already finished"):
        assembler.add_row("jct_late", COLUMNS["agi_amount"])
    with pytest.raises(RuntimeError, match="already finished"):
        assembler.finish()


def test_a_refused_first_batch_adds_no_rows() -> None:
    """A batch refused for a column of the wrong length leaves no row behind:
    neither the column it refused nor the columns read before it."""

    assembler = TargetRowAssembler(HOUSEHOLD_IDS)
    with pytest.raises(ValueError, match="shape"):
        assembler.add_batch(
            np.arange(0, 7),
            {"agi_amount": COLUMNS["agi_amount"], "returns_with_nan": np.ones(6)},
        )

    rows = assembler.finish()

    assert rows.row_names == ()
    assert rows.matrix.shape == (0, len(HOUSEHOLD_IDS))


def test_a_batch_after_a_refused_first_batch_may_hold_other_columns() -> None:
    assembler = TargetRowAssembler(HOUSEHOLD_IDS)
    with pytest.raises(ValueError, match="shape"):
        assembler.add_batch(
            np.arange(0, 7),
            {"agi_amount": COLUMNS["agi_amount"], "returns_with_nan": np.ones(6)},
        )
    refused_columns_recorded = False
    try:
        assembler.add_batch(np.arange(0, 7), {"tanf": COLUMNS["agi_amount"]})
    except ValueError:
        refused_columns_recorded = True

    assert not refused_columns_recorded
    assert assembler.finish().row_names == ("tanf",)


def test_more_households_than_int32_indices_hold_are_refused(monkeypatch) -> None:
    monkeypatch.setattr(target_rows_module, "_ROW_INDEX_LIMIT", 6)
    with pytest.raises(ValueError, match="int32 column indices"):
        TargetRowAssembler(HOUSEHOLD_IDS)


def test_more_stored_values_than_int32_offsets_hold_are_refused(monkeypatch) -> None:
    assembler = TargetRowAssembler(HOUSEHOLD_IDS)
    assembler.add_row("seven_values", np.ones(7))
    assembler.add_row("one_value", np.eye(7)[0])
    monkeypatch.setattr(target_rows_module, "_ROW_INDEX_LIMIT", 7)
    with pytest.raises(ValueError, match="int32 row offsets"):
        assembler.finish()


def test_a_constraint_matrix_beyond_int32_offsets_is_refused(monkeypatch) -> None:
    assembler = TargetRowAssembler(HOUSEHOLD_IDS)
    assembler.add_row("seven_values", np.ones(7))
    rows = assembler.finish()
    monkeypatch.setattr(target_rows_module, "_ROW_INDEX_LIMIT", 13)
    targets = (
        _spec("first", measure="seven_values"),
        _spec("second", measure="seven_values"),
    )
    with pytest.raises(ValueError, match="int32 row offsets"):
        constraint_matrix_for_targets(rows, targets)


def test_a_constraint_matrix_for_more_households_than_int32_indices_hold_is_refused(
    monkeypatch,
) -> None:
    """Stored rows may hold int64 household positions; the matrix casts them
    to int32 column indices, which must still reach every household."""

    rows = assembled_rows().finish()
    monkeypatch.setattr(target_rows_module, "_ROW_INDEX_LIMIT", 6)
    with pytest.raises(ValueError, match="int32 column indices"):
        constraint_matrix_for_targets(rows, (_spec("agi_amount"),))


def test_rows_from_household_columns_equal_the_rows_built_batch_by_batch() -> None:
    household = pd.DataFrame(
        {
            "household_id": HOUSEHOLD_IDS,
            **COLUMNS,
            "integer_count": np.asarray([0, 1, 0, 2, 0, 0, 3], dtype=np.int64),
            "flag": np.asarray([True, False, False, True, False, True, False]),
        }
    )
    names = (*COLUMNS, "integer_count", "flag")
    from_columns = target_rows_from_household_columns(household, names)

    built = TargetRowAssembler(HOUSEHOLD_IDS)
    for start, stop in ((0, 4), (4, 7)):
        built.add_batch(
            np.arange(start, stop),
            {name: household[name].to_numpy()[start:stop] for name in names},
        )
    assert rows_equal(from_columns, built.finish())
    assert_rows_are_columns_without_zeros(
        from_columns, {name: household[name].to_numpy() for name in names}
    )


def test_the_constraint_matrix_takes_each_target_row_by_measure_in_target_order() -> (
    None
):
    rows = assembled_rows(batch_bounds=((0, 3), (3, 7))).finish()
    household = pd.DataFrame(
        {
            "household_id": HOUSEHOLD_IDS,
            "household_input": np.asarray([0.0, 2.0, 0.0, 0.0, 1.5, 0.0, 0.0]),
        }
    )
    targets = (
        _spec("nan_target", measure="returns_with_nan"),
        _spec("agi_amount"),
        _spec("agi_amount_again", measure="agi_amount"),
        _spec("household_input"),
        _spec("all_zero"),
    )

    matrix = constraint_matrix_for_targets(rows, targets, household=household)

    assert matrix.shape == (len(targets), len(HOUSEHOLD_IDS))
    assert matrix.data.dtype == np.float64
    assert matrix.indices.dtype == np.int32
    assert matrix.indptr.dtype == np.int32
    expected = [
        COLUMNS["returns_with_nan"],
        COLUMNS["agi_amount"],
        COLUMNS["agi_amount"],
        household["household_input"].to_numpy(),
        COLUMNS["all_zero"],
    ]
    for position, column in enumerate(expected):
        start, stop = matrix.indptr[position], matrix.indptr[position + 1]
        nonzero = np.flatnonzero(column)
        np.testing.assert_array_equal(matrix.indices[start:stop], nonzero)
        np.testing.assert_array_equal(
            float_bits(matrix.data[start:stop]), float_bits(column[nonzero])
        )


def test_a_stored_row_wins_over_a_household_column_of_the_same_name() -> None:
    rows = assembled_rows().finish()
    household = pd.DataFrame(
        {"household_id": HOUSEHOLD_IDS, "agi_amount": np.ones(len(HOUSEHOLD_IDS))}
    )

    matrix = constraint_matrix_for_targets(
        rows, (_spec("agi_amount"),), household=household
    )

    np.testing.assert_array_equal(matrix.indices, np.flatnonzero(COLUMNS["agi_amount"]))


def test_the_constraint_matrix_refuses_a_measure_with_no_row_or_column() -> None:
    rows = assembled_rows().finish()
    with pytest.raises(KeyError, match="unknown_measure"):
        constraint_matrix_for_targets(rows, (_spec("unknown_measure"),))


@pytest.mark.parametrize(
    ("target", "message"),
    [
        (_spec("agi_amount", filter="returns_with_nan"), "filter"),
        (_spec("agi_amount", entity="person"), "household values only"),
    ],
    ids=["filter", "person entity"],
)
def test_the_constraint_matrix_refuses_targets_rows_cannot_hold(
    target, message
) -> None:
    rows = assembled_rows().finish()
    with pytest.raises(ValueError, match=message):
        constraint_matrix_for_targets(rows, (target,))


def test_the_constraint_matrix_refuses_a_household_table_of_other_households() -> None:
    rows = assembled_rows().finish()
    household = pd.DataFrame(
        {"household_id": HOUSEHOLD_IDS[::-1], "household_input": np.ones(7)}
    )
    with pytest.raises(ValueError, match="households differ"):
        constraint_matrix_for_targets(
            rows, (_spec("household_input"),), household=household
        )


def test_the_constraint_matrix_refuses_rows_of_another_entity() -> None:
    with pytest.raises(ValueError, match="'person' records"):
        constraint_matrix_for_targets(rows_of_people(), (_spec("agi_amount"),))


# ---------------------------------------------------------------------------
# One measure laid out over every household
# ---------------------------------------------------------------------------


def _laid_out(column: np.ndarray) -> np.ndarray:
    """``column`` as its row gives it back: each zero of either sign as +0.0."""

    return np.where(column == 0.0, 0.0, column)


def test_household_values_lay_each_row_out_over_every_household() -> None:
    rows = assembled_rows(batch_bounds=BATCH_BOUNDS["uneven batches"]).finish()

    for name, column in COLUMNS.items():
        values = household_values(rows, name)
        assert values.dtype == np.float64
        assert values.shape == (len(HOUSEHOLD_IDS),)
        np.testing.assert_array_equal(
            float_bits(values), float_bits(_laid_out(column)), name
        )


def test_household_values_read_a_household_column_no_row_holds() -> None:
    rows = assembled_rows().finish()
    household = pd.DataFrame(
        {
            "household_id": HOUSEHOLD_IDS,
            "household_input": np.arange(7, dtype=np.int64),
            "agi_amount": np.full(7, 9.0),
        }
    )

    from_input = household_values(rows, "household_input", household=household)
    assert from_input.dtype == np.float64
    np.testing.assert_array_equal(from_input, np.arange(7, dtype=np.float64))
    # A stored row is read before a household column of its name.
    np.testing.assert_array_equal(
        float_bits(household_values(rows, "agi_amount", household=household)),
        float_bits(_laid_out(COLUMNS["agi_amount"])),
    )
    with pytest.raises(KeyError, match="no_such_measure"):
        household_values(rows, "no_such_measure", household=household)
    with pytest.raises(KeyError, match="household_input"):
        household_values(rows, "household_input")


def test_household_values_refuse_a_household_table_in_another_order() -> None:
    rows = assembled_rows().finish()
    household = pd.DataFrame({"household_id": HOUSEHOLD_IDS[::-1].copy()})

    with pytest.raises(ValueError, match="households differ"):
        household_values(rows, "agi_amount", household=household)


def test_household_values_refuse_rows_of_another_entity() -> None:
    with pytest.raises(ValueError, match="'person' records"):
        household_values(rows_of_people(), "agi_amount")
