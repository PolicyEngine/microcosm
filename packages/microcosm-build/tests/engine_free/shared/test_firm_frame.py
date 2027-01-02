"""The root firm ``Frame`` and its targets (microcosm#2090)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.firms import (
    FIRM_ENTITY,
    compile_firm_targets,
    firm_frame,
    in_cell,
    replace_firm_table,
)
from microcosm.calibrate.target import Target
from microcosm.frame import EntitySchema
from microcosm.frame.weights import WeightKind


def _firms() -> pd.DataFrame:
    return pd.DataFrame({"firm_id": [5, 9, 2], "x": [1.0, 2.0, 4.0], "cell": [0, 1, 1]})


def test_the_frame_is_a_root_frame_in_the_tables_order() -> None:
    frame = firm_frame(_firms(), np.array([2.0, 3.0, 5.0]))
    assert frame.schema == EntitySchema.root(FIRM_ENTITY)
    assert frame.schema.is_root
    pd.testing.assert_frame_equal(frame.table(FIRM_ENTITY), _firms())
    weights = frame.weights_for(FIRM_ENTITY)
    assert weights.values.tolist() == [2.0, 3.0, 5.0]
    assert weights.kind is WeightKind.DESIGN


def test_the_callers_table_is_not_changed() -> None:
    columns = _firms().drop(columns="firm_id")
    frame = firm_frame(columns, np.ones(3), firm_id=np.array([1, 2, 3]))
    assert list(columns) == ["x", "cell"]
    assert frame.table(FIRM_ENTITY)["firm_id"].tolist() == [1, 2, 3]


def test_the_weight_kind_is_passed_through_and_firm_id_wins() -> None:
    frame = firm_frame(
        _firms(),
        np.ones(3),
        firm_id=np.array([7, 8, 9]),
        kind=WeightKind.CALIBRATED,
    )
    assert frame.table(FIRM_ENTITY)["firm_id"].tolist() == [7, 8, 9]
    assert frame.weights_for(FIRM_ENTITY).kind is WeightKind.CALIBRATED


def test_repeated_firm_ids_are_refused() -> None:
    with pytest.raises(ValueError):
        firm_frame(_firms(), np.ones(3), firm_id=np.array([1, 1, 2]))


def test_targets_compile_to_one_row_each_over_firms() -> None:
    frame = firm_frame(_firms(), np.array([2.0, 3.0, 5.0]))
    problem = compile_firm_targets(
        frame,
        [
            Target(name="all", entity=FIRM_ENTITY, measure="x", value=10.0),
            Target(
                name="cell_1",
                entity=FIRM_ENTITY,
                measure="x",
                filter=in_cell("cell", 1),
                value=7.0,
            ),
        ],
    )
    np.testing.assert_array_equal(
        problem.matrix.toarray(), [[1.0, 2.0, 4.0], [0.0, 2.0, 4.0]]
    )
    np.testing.assert_array_equal(problem.target_vector, [10.0, 7.0])


def test_a_target_that_cannot_be_compiled_is_refused_not_skipped() -> None:
    frame = firm_frame(_firms(), np.ones(3))
    targets = [
        Target(name="found", entity=FIRM_ENTITY, measure="x", value=3.0),
        Target(name="lost", entity=FIRM_ENTITY, measure="absent", value=1.0),
    ]
    with pytest.raises(ValueError, match="could not be compiled: lost"):
        compile_firm_targets(frame, targets)


def test_replacing_the_firm_table_keeps_the_frames_weights() -> None:
    table = _firms().assign(w=[2.0, 3.0, 4.0])
    frame = firm_frame(table, table["w"].to_numpy(), kind=WeightKind.CALIBRATED)
    changed = replace_firm_table(
        frame, table.assign(extra=[1, 2, 3]), weight_column="w"
    )
    assert changed.table(FIRM_ENTITY)["extra"].tolist() == [1, 2, 3]
    assert changed.weights_for(FIRM_ENTITY) is frame.weights_for(FIRM_ENTITY)
    assert "extra" not in frame.table(FIRM_ENTITY)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: t.iloc[:2], "row count from 3 to 2"),
        (lambda t: t.iloc[::-1], "firm ids or their order"),
        (lambda t: t.assign(w=np.nextafter(t["w"], np.inf)), "changed w"),
    ],
)
def test_a_step_that_moves_rows_or_weights_is_refused(change, message) -> None:
    table = _firms().assign(w=[2.0, 3.0, 4.0])
    frame = firm_frame(table, table["w"].to_numpy())
    with pytest.raises(ValueError, match=message):
        replace_firm_table(frame, change(table), weight_column="w")
