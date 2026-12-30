"""Portable matrix/solution artifacts retain axes and reject corrupt inputs."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from microcosm.calibrate import (
    CalibrationProblem,
    Target,
    TargetSet,
    artifacts,
    build_constraint_matrix,
)
from microcosm.calibrate.artifacts import (
    decode_calibration_result,
    decode_problem,
    decode_solution,
    encode_calibration_result,
    encode_problem,
    encode_solution,
)
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights


def problem():
    targets = (
        Target("count", "household", lambda f: np.ones(2), value=10, period=2024),
        Target("money", "household", "money", value=21, period="2025"),
    )
    return CalibrationProblem(
        sparse.csr_array([[1.0, 1.0], [2.0, 5.0]]),
        np.array([10.0, 21.0]),
        tuple(t.row_name for t in targets),
        Weights(np.array([2.0, 3.0]), WeightKind.IMPORTANCE),
        "household",
        targets,
    )


def test_problem_roundtrip_is_deterministic_and_recompiles_bound_rows():
    payload = encode_problem(
        problem(), entity_ids=(10, 20), bindings={"selector": "all"}
    )
    assert (
        encode_problem(problem(), entity_ids=(10, 20), bindings={"selector": "all"})
        == payload
    )
    restored = decode_problem(payload)
    assert restored.entity_ids == (10, 20)
    assert restored.problem.names == problem().names
    assert restored.bindings == {"selector": "all"}
    np.testing.assert_array_equal(
        restored.problem.matrix.toarray(), problem().matrix.toarray()
    )
    frame = Frame(
        {
            "person": pd.DataFrame(
                {"person_id": [1, 2], "person_household_id": [10, 20]}
            ),
            "household": pd.DataFrame({"household_id": [10, 20]}),
        },
        EntitySchema(group_entities=("household",)),
        {"household": problem().initial_weights},
        pd.Series(["a", "a"]),
    )
    recompiled = build_constraint_matrix(
        frame, restored.to_target_set(), weight_entity="household"
    )
    np.testing.assert_array_equal(
        recompiled.matrix.toarray(), problem().matrix.toarray()
    )


def test_artifact_axes_and_solution_binding_are_strict():
    with pytest.raises(ValueError, match="unique"):
        encode_problem(problem(), entity_ids=(10, 10))
    with pytest.raises(ValueError, match="axis"):
        encode_problem(problem(), entity_ids=(10,))
    bound = decode_problem(encode_problem(problem(), entity_ids=(10, 20)))
    payload = encode_solution(
        [4.0, 6.0],
        entity_ids=(10, 20),
        problem_sha256=bound.sha256,
        diagnostics={"converged": True},
    )
    result = decode_solution(payload, problem_sha256=bound.sha256, entity_ids=(10, 20))
    np.testing.assert_array_equal(result.weights, [4.0, 6.0])
    with pytest.raises(ValueError, match="axis"):
        decode_solution(payload, entity_ids=(20, 10))
    with pytest.raises(ValueError, match="problem"):
        decode_solution(payload, problem_sha256="0" * 64)
    with pytest.raises(ValueError):
        decode_problem(payload)


def test_problem_target_definitions_do_not_densify_the_whole_sparse_system(monkeypatch):
    bound = decode_problem(encode_problem(problem(), entity_ids=(10, 20)))
    # Country matrices can have millions of households and thousands of rows.
    # Creating definitions must not materialize any dense contribution row.
    monkeypatch.setattr(
        sparse.csr_array, "toarray", lambda *a, **kw: pytest.fail("eager densification")
    )
    assert len(bound.to_target_set().targets) == 2


def test_complete_result_rebuild_preserves_dense_and_search_state(monkeypatch):
    import microcosm.calibrate.solve as solve
    from microcosm.calibrate import calibrate
    from microcosm.calibrate.graph_evidence import result_summary_data

    frame = Frame(
        {
            "person": pd.DataFrame(
                {"person_id": [1, 2], "person_household_id": [10, 20]}
            ),
            "household": pd.DataFrame({"household_id": [10, 20]}),
        },
        EntitySchema(group_entities=("household",)),
        {"household": problem().initial_weights},
        pd.Series(["a", "a"]),
    )
    bound = decode_problem(
        encode_problem(
            problem(), entity_ids=(10, 20), target_metadata=({"se": 2.0}, {})
        )
    )
    for penalty in (0.0, 0.01):
        result = calibrate(
            frame,
            bound.to_target_set(),
            epochs=3,
            seed=17,
            mass="free",
            l0_lambda=penalty,
        )
        payload = encode_calibration_result(
            result, entity_ids=(10, 20), problem_sha256=bound.sha256
        )
        with monkeypatch.context() as context:
            context.setattr(
                solve, "_optimize", lambda *a, **kw: pytest.fail("replay optimized")
            )
            restored = decode_calibration_result(payload, frame=frame, problem=bound)
        np.testing.assert_array_equal(restored.weights, result.weights)
        np.testing.assert_array_equal(restored.loss_trajectory, result.loss_trajectory)
        assert restored.options == result.options
        summary = result_summary_data(restored, bound)
        rows = summary["tables"]["targets"]
        assert rows[0]["uncertainty"] == {"status": "recorded", "se": 2.0}
        assert rows[1]["uncertainty"] == {"status": "not_recorded"}
        assert [row["achieved"] for row in rows] == [
            diagnostic.final_estimate for diagnostic in restored.diagnostics
        ]
        assert summary["overview"]["final_weights"]["total"] == pytest.approx(
            restored.weights.sum()
        )
        assert "entity_ids" not in summary and "weights" not in summary
        if penalty:
            np.testing.assert_array_equal(
                restored.gate_open_probabilities, result.gate_open_probabilities
            )


def test_compiled_rows_guard_the_axis_without_iterating_the_id_column(monkeypatch):
    """Every compiled row checks the frame's entity axis against one shared
    array with a vectorised comparison. Rebuilding the axis as a Python tuple
    per row made 22,053 local rows over a 1.6 million-household pool cost
    ~3.5e10 scalar conversions (the first K=25 UK dense build, 2026-10-05)."""
    restored = decode_problem(encode_problem(problem(), entity_ids=(10, 20)))
    targets = restored.to_target_set()
    axes = {id(target.measure.axis) for target in targets.targets}
    assert len(axes) == 1
    assert targets.targets[0].measure.axis.dtype == np.int64

    def frame_for(ids):
        return Frame(
            {
                "person": pd.DataFrame(
                    {"person_id": [1, 2], "person_household_id": list(ids)}
                ),
                "household": pd.DataFrame({"household_id": list(ids)}),
            },
            EntitySchema(group_entities=("household",)),
            {"household": problem().initial_weights},
            pd.Series(["a", "a"]),
        )

    def refuse_iteration(self):
        raise AssertionError("the axis guard must not iterate the id column")

    monkeypatch.setattr(pd.Series, "__iter__", refuse_iteration)
    recompiled = build_constraint_matrix(
        frame_for((10, 20)), targets, weight_entity="household"
    )
    np.testing.assert_array_equal(
        recompiled.matrix.toarray(), problem().matrix.toarray()
    )
    # A frame on another axis (same length, valid ascending ids) is refused.
    with pytest.raises(ValueError, match="exact ordered entity axis"):
        targets.targets[0].measure(frame_for((10, 30)))


HOUSEHOLD_IDS = (10, 20, 30, 40)
AXIS_REFUSAL = "Compiled contribution requires its exact ordered entity axis."


def households_frame(household_ids=HOUSEHOLD_IDS):
    """Four households with five people; the second household has two."""
    first, second, third, fourth = household_ids
    return Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": [1, 2, 3, 4, 5],
                    "person_household_id": [first, second, second, third, fourth],
                    "age": [30.0, 41.0, 12.0, 67.0, 5.0],
                }
            ),
            "household": pd.DataFrame({"household_id": list(household_ids)}),
        },
        EntitySchema(group_entities=("household",)),
        {"household": Weights(np.array([2.0, 3.0, 4.0, 5.0]), WeightKind.IMPORTANCE)},
        pd.Series(["a", "a", "a", "b", "b"]),
    )


def all_households_count(frame):
    return np.ones(frame.n("household"))


def stored_row_problem():
    """Rows a stored problem can hold: negative values, a stored zero and a
    stored negative zero, columns out of order, an empty row and a row of a
    person-level target, collapsed onto households when it was compiled."""
    targets = (
        Target("negative", "household", all_households_count, value=1.0),
        Target("stored_zero", "household", "money", value=7.0, period=2025),
        Target("unsorted", "household", all_households_count, value=-0.5),
        Target("empty", "household", "money", value=0.0),
        Target("people_age", "person", "age", value=155.0),
    )
    matrix = sparse.csr_array(
        (
            np.array([-1.5, 2.25, 0.0, -0.0, 7.0, 4.0, -5.0, 0.5, 30.0, 53.0, 67.0]),
            np.array([0, 2, 1, 2, 3, 3, 0, 1, 0, 1, 2], dtype=np.int64),
            np.array([0, 2, 5, 8, 8, 11], dtype=np.int64),
        ),
        shape=(5, 4),
    )
    return CalibrationProblem(
        matrix,
        np.array([target.value for target in targets]),
        tuple(target.row_name for target in targets),
        Weights(np.array([2.0, 3.0, 4.0, 5.0]), WeightKind.IMPORTANCE),
        "household",
        targets,
    )


def problem_from_full_length_rows(full_rows, targets, frame):
    """The problem ``build_constraint_matrix`` compiles from full-length rows."""
    data_parts, index_parts, row_starts = [], [], [0]
    for row in full_rows:
        held = np.flatnonzero(row)
        index_parts.append(held.astype(np.int64))
        data_parts.append(row[held].astype(np.float64))
        row_starts.append(row_starts[-1] + len(held))
    matrix = sparse.csr_array(
        (
            np.concatenate(data_parts),
            np.concatenate(index_parts),
            np.asarray(row_starts, dtype=np.int64),
        ),
        shape=(len(full_rows), frame.n("household")),
    )
    return CalibrationProblem(
        matrix,
        np.asarray([target.value for target in targets], dtype=np.float64),
        tuple(target.row_name for target in targets),
        frame.resolve_weights("household"),
        "household",
        tuple(targets),
    )


def assert_same_problem_bytes(actual, expected):
    for name in ("data", "indices", "indptr"):
        actual_array = getattr(actual.matrix, name)
        expected_array = getattr(expected.matrix, name)
        assert actual_array.dtype == expected_array.dtype, name
        assert actual_array.tobytes() == expected_array.tobytes(), name
    assert actual.matrix.shape == expected.matrix.shape
    assert actual.names == expected.names
    assert actual.target_vector.dtype == expected.target_vector.dtype
    assert actual.target_vector.tobytes() == expected.target_vector.tobytes()
    assert actual.skipped == expected.skipped


def test_stored_rows_compile_from_their_sparse_entries_with_the_dense_bytes(
    monkeypatch,
):
    """A stored problem's rows compile from their stored entries, never from
    a full-length row, into the bytes the full-length rows compile to."""
    frame = households_frame()
    bound = decode_problem(
        encode_problem(stored_row_problem(), entity_ids=HOUSEHOLD_IDS)
    )
    targets = bound.to_target_set()
    # SciPy's own densification of the stored rows: the full-length rows.
    full_rows = bound.problem.matrix.toarray()
    for index, target in enumerate(targets):
        row = target.measure(frame)
        assert row.dtype == np.float64
        assert row.tobytes() == full_rows[index].tobytes()
    expected = problem_from_full_length_rows(full_rows, targets, frame)

    with monkeypatch.context() as patch:
        patch.setattr(
            sparse.csr_array,
            "toarray",
            lambda *args, **kwargs: pytest.fail("a stored row was densified"),
        )
        patch.setattr(
            artifacts._CompiledRow,
            "__call__",
            lambda *args, **kwargs: pytest.fail(
                "a stored row was evaluated at full length"
            ),
        )
        compiled = build_constraint_matrix(frame, targets, "household")

    assert_same_problem_bytes(compiled, expected)
    assert all(
        actual is declared
        for actual, declared in zip(compiled.targets, targets, strict=True)
    )
    assert encode_problem(compiled, entity_ids=HOUSEHOLD_IDS) == encode_problem(
        expected, entity_ids=HOUSEHOLD_IDS
    )

    # A frame whose households differ skips every stored row with the reason
    # the full-length row gives.
    other_frame = households_frame((10, 20, 30, 50))
    households = Target("households", "household", all_households_count, value=4.0)
    refused = build_constraint_matrix(
        other_frame, TargetSet([*targets, households]), "household"
    )
    full_length_reasons = []
    for target in targets:
        with pytest.raises(ValueError) as refusal:
            target.measure(other_frame)
        full_length_reasons.append(str(refusal.value))
    assert full_length_reasons == [AXIS_REFUSAL] * len(targets)
    assert [skip.reason for skip in refused.skipped] == full_length_reasons
    assert refused.names == (households.row_name,)

    # A non-finite stored value skips its row with the full-length reason.
    non_finite_rows = sparse.csr_array(
        (
            np.array([1.0, np.nan, np.inf, 2.0, -np.inf]),
            np.array([0, 2, 1, 2, 3], dtype=np.int64),
            np.array([0, 2, 5], dtype=np.int64),
        ),
        shape=(2, 4),
    )
    non_finite_targets = (
        Target("nan_row", "household", "money", value=1.0),
        Target("infinite_row", "household", "money", value=2.0),
    )
    stored = artifacts.compiled_row_targets(
        non_finite_targets,
        non_finite_rows,
        entity="household",
        entity_ids=HOUSEHOLD_IDS,
    )
    full_length = TargetSet(
        [
            replace(target, measure=lambda _frame, row=row: row)
            for target, row in zip(
                non_finite_targets, non_finite_rows.toarray(), strict=True
            )
        ]
    )
    from_stored = build_constraint_matrix(
        frame, TargetSet([*stored, households]), "household"
    )
    from_full_length = build_constraint_matrix(
        frame, TargetSet([*full_length, households]), "household"
    )
    assert [skip.reason for skip in from_stored.skipped] == [
        skip.reason for skip in from_full_length.skipped
    ]
    assert [skip.reason for skip in from_stored.skipped] == [
        "compiled row has 1 non-finite value(s) (a measure produced NaN/inf on "
        "the entity).",
        "compiled row has 2 non-finite value(s) (a measure produced NaN/inf on "
        "the entity).",
    ]
    assert_same_problem_bytes(
        replace(from_stored, skipped=()), replace(from_full_length, skipped=())
    )


def test_stored_rows_check_the_household_order_once_per_compile(monkeypatch):
    """One compile reads the household id column once for all its stored
    rows, beside ``build_constraint_matrix``'s own check of the entity name."""
    frame = households_frame()
    source = stored_row_problem()
    three_rows = CalibrationProblem(
        source.matrix[:3],
        source.target_vector[:3],
        source.names[:3],
        source.initial_weights,
        "household",
        source.targets[:3],
    )
    targets = decode_problem(
        encode_problem(three_rows, entity_ids=HOUSEHOLD_IDS)
    ).to_target_set()
    household_reads = []
    real_table = Frame.table

    def counted_table(self, entity):
        if entity == "household":
            household_reads.append(entity)
        return real_table(self, entity)

    with monkeypatch.context() as patch:
        patch.setattr(Frame, "table", counted_table)
        build_constraint_matrix(frame, targets, "household")
        reads_for_three_rows = len(household_reads)
        household_reads.clear()
        build_constraint_matrix(frame, TargetSet(targets.targets[:1]), "household")
        reads_for_one_row = len(household_reads)

    assert reads_for_three_rows == reads_for_one_row == 2


def test_compiled_row_targets_refuse_rows_off_their_household_order():
    """Stored rows need one target per row and one id per column, and compile
    only on a frame whose households are their ids, in their order."""
    targets = (
        Target("first", "household", "money", value=1.0),
        Target("second", "person", "age", value=2.0),
    )
    rows = sparse.csr_array(np.array([[1.0, 0.0, 2.0, 0.0], [0.0, 3.0, 0.0, 4.0]]))
    with pytest.raises(ValueError, match="2 rows"):
        artifacts.compiled_row_targets(
            targets[:1], rows, entity="household", entity_ids=HOUSEHOLD_IDS
        )
    with pytest.raises(ValueError, match="4 columns"):
        artifacts.compiled_row_targets(
            targets, rows, entity="household", entity_ids=HOUSEHOLD_IDS[:3]
        )

    stored = artifacts.compiled_row_targets(
        targets, rows, entity="household", entity_ids=HOUSEHOLD_IDS
    )
    assert [target.entity for target in stored] == ["household", "household"]
    assert [target.filter for target in stored] == [None, None]
    compiled = build_constraint_matrix(households_frame(), stored, "household")
    np.testing.assert_array_equal(compiled.matrix.toarray(), rows.toarray())
    households = Target("households", "household", all_households_count, value=4.0)
    refused = build_constraint_matrix(
        households_frame((10, 20, 30, 50)),
        TargetSet([*stored, households]),
        "household",
    )
    assert [skip.reason for skip in refused.skipped] == [AXIS_REFUSAL, AXIS_REFUSAL]


def test_stored_rows_that_repeat_a_column_compile_to_the_rows_scipy_densifies():
    """A stored row that holds one column more than once compiles to the row
    SciPy densifies from it, its repeats added in their stored order."""
    frame = households_frame()
    # A hundred entries over the four households, then two more for the
    # second household; their sum depends on the order they are added in.
    columns = np.array([*([0, 1, 2, 3] * 25), 1, 1], dtype=np.int64)
    values = np.array([*([0.5] * 100), 1e16, -1e16])
    shuffled = np.random.default_rng(1).permutation(len(columns))
    rows = sparse.csr_array(
        (
            np.concatenate([values, values[shuffled]]),
            np.concatenate([columns, columns[shuffled]]),
            np.array([0, len(columns), 2 * len(columns)], dtype=np.int64),
        ),
        shape=(2, len(HOUSEHOLD_IDS)),
    )
    targets = (
        Target("repeats_at_the_end", "household", "money", value=1.0),
        Target("repeats_shuffled", "household", "money", value=2.0),
    )
    stored = artifacts.compiled_row_targets(
        targets, rows, entity="household", entity_ids=HOUSEHOLD_IDS
    )
    full_rows = rows.toarray()
    for index, target in enumerate(stored):
        assert target.measure(frame).tobytes() == full_rows[index].tobytes()
    assert_same_problem_bytes(
        build_constraint_matrix(frame, stored, "household"),
        problem_from_full_length_rows(full_rows, stored, frame),
    )


@pytest.mark.parametrize(
    ("values", "value_type"),
    [
        ([1.0, 1e8, 1.0, -1e8, 2.0], np.float32),
        ([1, 2**53, 1, 1, 2], np.int64),
    ],
)
def test_stored_rows_of_another_value_type_sum_their_repeats_in_that_type(
    values, value_type
):
    """A stored matrix of float32 or integer values that repeats a column
    compiles to the rows SciPy densifies in that type, converted to float64."""
    frame = households_frame()
    rows = sparse.csr_array(
        (
            np.asarray(values, dtype=value_type),
            np.array([0, 1, 1, 1, 2], dtype=np.int64),
            np.array([0, 5], dtype=np.int64),
        ),
        shape=(1, len(HOUSEHOLD_IDS)),
    )
    stored = artifacts.compiled_row_targets(
        [Target("repeats", "household", "money", value=1.0)],
        rows,
        entity="household",
        entity_ids=HOUSEHOLD_IDS,
    )
    full_rows = rows.toarray().astype(np.float64)
    (stored_target,) = stored
    assert stored_target.measure(frame).tobytes() == full_rows[0].tobytes()
    assert_same_problem_bytes(
        build_constraint_matrix(frame, stored, "household"),
        problem_from_full_length_rows(full_rows, stored, frame),
    )


def test_a_stored_row_relabelled_onto_the_weights_entity_is_skipped_as_before():
    """A stored row of people whose target is relabelled to households is
    skipped with the reason its full-length row gives, not compiled into the
    households' columns."""
    frame = households_frame()
    person_ids = tuple(frame.table("person")["person_id"].tolist())
    person_rows = sparse.csr_array(np.array([[30.0, 41.0, 0.0, 0.0, 5.0]]))
    (stored,) = artifacts.compiled_row_targets(
        [Target("people_age", "person", "age", value=76.0)],
        person_rows,
        entity="person",
        entity_ids=person_ids,
    )
    relabelled = replace(stored, entity="household")
    full_length = replace(relabelled, measure=lambda _frame: person_rows.toarray()[0])
    households = Target("households", "household", all_households_count, value=4.0)
    from_stored = build_constraint_matrix(
        frame, TargetSet([relabelled, households]), "household"
    )
    from_full_length = build_constraint_matrix(
        frame, TargetSet([full_length, households]), "household"
    )
    assert len(from_full_length.skipped) == 1
    assert [skip.reason for skip in from_stored.skipped] == [
        skip.reason for skip in from_full_length.skipped
    ]
    assert_same_problem_bytes(
        replace(from_stored, skipped=()), replace(from_full_length, skipped=())
    )
