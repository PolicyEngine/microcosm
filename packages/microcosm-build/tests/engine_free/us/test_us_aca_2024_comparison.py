"""The release tool's 2024 comparison of the ACA full-price stayers (#2373).

A stayer holds ``takes_up_unsubsidized_aca_marketplace`` on top of a 2024
credit, for the years after the credit is gone. Stages after the ACA stage can
take that credit away, so just before the weights are fitted
``_with_aca_2024_unchanged`` compares 2024 with the yes and without it and sets
the yes back to no where 2024 would move. ``_main`` compares again on the
export frame. The other-health-insurance stage, which runs before the first
comparison, never sees a stayer's yes. Here a stand-in answers for policyengine-us, and all units are
made up; ``engine_scenario/us/test_us_aca_full_price_stayers_engine.py`` runs
the comparison on the engine.
"""

from __future__ import annotations

import ast
import inspect
import json
import textwrap
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.aca_take_up import us_aca_full_price_stayers
from microcosm.frame import (
    US_SCHEMA,
    Frame,
    MassChangeRecord,
    WeightKind,
    Weights,
)
from test_support.microcosm_build.us_batched_target_materialization import (
    _load_builder_module,
)

YES = "takes_up_unsubsidized_aca_marketplace"

#: The four stayers of ``_frame``, one in each of households 1 to 4. The
#: stand-in gives the first three a reason to be set back.
NO_CREDIT, ENROLLMENT_MOVES, CREDIT_MOVES, MATCHES = 10, 20, 30, 40
#: Lives with ``MATCHES``, takes its credit and holds no yes.
SAME_HOUSEHOLD = 41
#: Buys a plan without a 2024 credit.
BUYER = 50
#: Has neither a credit nor a yes.
OUTSIDE = 60

#: What the stand-in returns for a unit in the Marketplace with a credit.
IN_WITH_A_CREDIT = {
    "aca_ptc_before_filing_gate": 5_000.0,
    "enrolls_in_aca_marketplace": True,
    "person_receives_aca": 1.0,
    "assigned_aca_ptc": 5_000.0,
}


@pytest.fixture(scope="module")
def builder():
    return _load_builder_module()


def _frame(
    *, stayers: bool = True, households: tuple[int, ...] = (1, 2, 3, 4, 4, 5, 6)
) -> Frame:
    """Seven tax units of one person each, in six households unless a test says
    otherwise. A household's weight is its ID."""

    units = [NO_CREDIT, ENROLLMENT_MOVES, CREDIT_MOVES, MATCHES]
    units += [SAME_HOUSEHOLD, BUYER, OUTSIDE]
    household_ids = np.unique(households)
    people = np.arange(1, 8)
    person = pd.DataFrame(
        {
            "person_id": people,
            "person_household_id": list(households),
            "person_tax_unit_id": units,
            "age": np.linspace(30.0, 60.0, 7),
        }
    )
    tables = {"person": person}
    for entity in ("spm_unit", "family", "marital_unit"):
        person[f"person_{entity}_id"] = people
        tables[entity] = pd.DataFrame({f"{entity}_id": people})
    tables["tax_unit"] = pd.DataFrame(
        {
            "tax_unit_id": units,
            "takes_up_aca_if_eligible": [True] * 6 + [False],
            YES: [stayers] * 4 + [False, True, False],
            "aca_take_up_draw": np.array([0.1] * 6 + [0.9], dtype=np.float32),
            "aca_take_up_reference_coshare": np.array(
                [0.4] * 5 + [1.0] * 2, dtype=np.float32
            ),
        }
    )
    tables["household"] = pd.DataFrame({"household_id": household_ids})
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(household_ids.astype(np.float64), WeightKind.DESIGN)},
        mass_log=(
            MassChangeRecord(
                entity="household",
                old_total=20.0,
                new_total=21.0,
                declared_factor=None,
                reason="fixture",
            ),
        ),
        metadata={"fixture_receipt": {"step": "base_load"}},
    )


def _answers(unit: int, yes: bool) -> dict[str, object]:
    """2024 for one unit: a reason of its own for each of the first three."""

    if unit == NO_CREDIT:
        # Out of the Marketplace with the yes and without it.
        return dict.fromkeys(IN_WITH_A_CREDIT, 0.0)
    if unit == ENROLLMENT_MOVES:
        return {**IN_WITH_A_CREDIT, "enrolls_in_aca_marketplace": yes}
    if unit == CREDIT_MOVES:
        return {**IN_WITH_A_CREDIT, "assigned_aca_ptc": 5_000.0 + yes}
    return dict(IN_WITH_A_CREDIT)


class _Batches:
    """The stand-in for ``_aca_2024_batch``, with what each call was given."""

    def __init__(self, answers: Callable[[int, bool], dict] = _answers) -> None:
        self.answers = answers
        self.units: list[list[int]] = []
        self.refused: list[bool] = []

    def __call__(
        self, batch_frame, *, batch, batches, refuse_population_aggregates
    ) -> pd.DataFrame:
        table = batch_frame.table("tax_unit")
        self.units.append(table["tax_unit_id"].tolist())
        self.refused.append(refuse_population_aggregates)
        rows = [
            {"tax_unit_id": unit, **self.answers(unit, bool(yes))}
            for unit, yes in zip(table["tax_unit_id"], table[YES], strict=True)
        ]
        # Out of order, so the caller has to place them by ID.
        return pd.DataFrame(rows[::-1])


def _yes_ids(frame: Frame) -> set[int]:
    units = frame.table("tax_unit")
    return set(units.loc[units[YES], "tax_unit_id"])


# ---------------------------------------------------------------------------
# 10 and 11. Setting the yes back
# ---------------------------------------------------------------------------


def test_stayers_whose_2024_would_move_are_set_back(
    builder, monkeypatch, capsys
) -> None:
    batches = _Batches()
    monkeypatch.setattr(builder, "_aca_2024_batch", batches)

    result, record = builder._with_aca_2024_unchanged(
        _frame(), maximum_microsim_batch_size=3
    )

    assert _yes_ids(result) == {MATCHES, BUYER}
    assert capsys.readouterr().out == (
        "ACA full-price stayers: 4 tax units hold a yes; 3 were set back to no "
        "before the weights are fitted, because their 2024 enrollment or credit "
        "would move or their 2024 credit is zero.\n"
    )
    assert record == {
        "tax_units_given_a_yes": 4,
        "weighted_tax_units_given_a_yes": 1.0 + 2.0 + 3.0 + 4.0,
        "tax_units_set_back_to_no": 3,
        "weighted_tax_units_set_back_to_no": 1.0 + 2.0 + 3.0,
    }
    # The record can go into the ACA take-up file and its staged copy.
    json.dumps(record, allow_nan=False)
    builder.US_STAGING_CONTENT_POLICY.validate_artifact_payload(
        {"full_price_stayers": record}, logical_name="us_aca_take_up"
    )
    # Whole households that hold a stayer, in batches of three, with the yes
    # and without it; then the household of the one stayer that is left.
    assert batches.units == [
        [NO_CREDIT, ENROLLMENT_MOVES, CREDIT_MOVES],
        [MATCHES, SAME_HOUSEHOLD],
        [NO_CREDIT, ENROLLMENT_MOVES, CREDIT_MOVES],
        [MATCHES, SAME_HOUSEHOLD],
        [MATCHES, SAME_HOUSEHOLD],
        [MATCHES, SAME_HOUSEHOLD],
    ]
    assert batches.refused == [True] * 6


def test_the_changes_name_each_unit_and_both_values(builder, monkeypatch) -> None:
    monkeypatch.setattr(builder, "_aca_2024_batch", _Batches())

    changes = builder._aca_2024_changes(_frame(), maximum_microsim_batch_size=None)

    assert changes.index.name == "tax_unit_id"
    assert changes.index.tolist() == [NO_CREDIT, ENROLLMENT_MOVES, CREDIT_MOVES]
    assert changes["full_price_stayer"].all()
    credit = changes.loc[CREDIT_MOVES]
    assert credit["assigned_aca_ptc"] == 5_001.0
    assert credit["assigned_aca_ptc_without"] == 5_000.0
    assert bool(changes.loc[ENROLLMENT_MOVES, "enrolls_in_aca_marketplace"])
    assert not changes.loc[ENROLLMENT_MOVES, "enrolls_in_aca_marketplace_without"]


@pytest.mark.parametrize(
    ("variable", "with_the_yes"),
    [
        ("enrolls_in_aca_marketplace", False),
        ("person_receives_aca", 2.0),
        ("assigned_aca_ptc", 5_000.5),
    ],
)
def test_a_move_in_any_one_value_is_enough(
    variable: str, with_the_yes: object, builder, monkeypatch
) -> None:
    def answers(unit: int, yes: bool) -> dict[str, object]:
        moves = unit == MATCHES and yes
        return {**IN_WITH_A_CREDIT, **({variable: with_the_yes} if moves else {})}

    monkeypatch.setattr(builder, "_aca_2024_batch", _Batches(answers))
    changes = builder._aca_2024_changes(_frame(), maximum_microsim_batch_size=None)
    assert changes.index.tolist() == [MATCHES]


def test_only_the_three_cells_change(builder, monkeypatch) -> None:
    frame = _frame()
    monkeypatch.setattr(builder, "_aca_2024_batch", _Batches())

    result, _record = builder._with_aca_2024_unchanged(
        frame, maximum_microsim_batch_size=None
    )

    before, after = frame.table("tax_unit"), result.table("tax_unit")
    set_back = before["tax_unit_id"].isin([NO_CREDIT, ENROLLMENT_MOVES, CREDIT_MOVES])
    assert after[YES].dtype == before[YES].dtype
    assert (after[YES] != before[YES]).tolist() == set_back.tolist()
    # A buyer without a 2024 credit keeps its yes.
    assert after.loc[after["tax_unit_id"].eq(BUYER), YES].all()
    pd.testing.assert_frame_equal(after.drop(columns=YES), before.drop(columns=YES))
    assert list(after.columns) == list(before.columns)
    for entity in frame.entities:
        if entity != "tax_unit":
            pd.testing.assert_frame_equal(result.table(entity), frame.table(entity))
        for column in frame.table(entity).columns:
            shared = np.shares_memory(
                result.table(entity)[column].to_numpy(),
                frame.table(entity)[column].to_numpy(),
            )
            assert shared == (column != YES), (entity, column)
    assert result.weights_for("household") is frame.weights_for("household")
    assert result.mass_log == frame.mass_log
    assert dict(result.metadata) == dict(frame.metadata)
    # The input still holds every yes.
    held = {NO_CREDIT, ENROLLMENT_MOVES, CREDIT_MOVES, MATCHES, BUYER}
    assert _yes_ids(frame) == held


# ---------------------------------------------------------------------------
# 12. Stopping, and nothing to compare
# ---------------------------------------------------------------------------


def test_a_unit_that_still_differs_stops_the_build(builder, monkeypatch) -> None:
    """The stayer that matched in the first comparison moves in the second."""

    batches = _Batches()

    def answers(unit: int, yes: bool) -> dict[str, object]:
        second = len(batches.units) > 2
        moves = {"assigned_aca_ptc": 5_000.0 + yes} if second else {}
        return {**_answers(unit, yes), **(moves if unit == MATCHES else {})}

    batches.answers = answers
    monkeypatch.setattr(builder, "_aca_2024_batch", batches)

    with pytest.raises(RuntimeError, match=r"3 tax units set back to no, 1 still.*40"):
        builder._with_aca_2024_unchanged(_frame(), maximum_microsim_batch_size=None)
    assert len(batches.units) == 4


def test_a_move_in_a_unit_that_holds_no_yes_stops_the_build(
    builder, monkeypatch
) -> None:
    """If a stayer's yes moves only another unit of its household, that unit's
    row names no stayer to set back, and the build may not go on."""

    stayer: dict[str, bool] = {}

    def answers(unit: int, yes: bool) -> dict[str, object]:
        if unit == MATCHES:
            stayer["holds_a_yes"] = yes
        moves = unit == SAME_HOUSEHOLD and stayer["holds_a_yes"]
        return {**IN_WITH_A_CREDIT, "person_receives_aca": 2.0 if moves else 1.0}

    monkeypatch.setattr(builder, "_aca_2024_batch", _Batches(answers))
    with pytest.raises(RuntimeError, match=r"0 tax units set back to no, 1 still.*41"):
        builder._with_aca_2024_unchanged(_frame(), maximum_microsim_batch_size=None)


def test_units_without_a_credit_that_live_with_a_stayer_stop_nothing(
    builder, monkeypatch
) -> None:
    """Only a stayer needs a 2024 credit, and only the stayers' yes is set to
    no. Were a buyer without a credit, or a unit that is out of the
    Marketplace, returned as well, there would be no yes of a stayer to set
    back, and every build with such a household would stop."""

    def answers(unit: int, yes: bool) -> dict[str, object]:
        if unit in (BUYER, OUTSIDE):
            nothing = dict.fromkeys(IN_WITH_A_CREDIT, 0.0)
            return {**nothing, "enrolls_in_aca_marketplace": yes}
        return dict(IN_WITH_A_CREDIT)

    batches = _Batches(answers)
    monkeypatch.setattr(builder, "_aca_2024_batch", batches)
    frame = _frame(households=(1, 2, 3, 4, 4, 4, 4))

    result, record = builder._with_aca_2024_unchanged(
        frame, maximum_microsim_batch_size=None
    )

    assert result is frame
    assert record["tax_units_set_back_to_no"] == 0
    # Both were compared, with the stayers' yes and without it.
    assert [{BUYER, OUTSIDE} <= set(units) for units in batches.units] == [True] * 2


def test_a_batch_that_loses_a_tax_unit_stops_the_build(builder, monkeypatch) -> None:
    batches = _Batches()
    monkeypatch.setattr(
        builder,
        "_aca_2024_batch",
        lambda frame, **options: batches(frame, **options).iloc[1:],
    )
    with pytest.raises(RuntimeError, match="did not return each tax unit"):
        builder._aca_2024_changes(_frame(), maximum_microsim_batch_size=None)


def test_a_frame_without_stayers_comes_back_and_runs_no_engine(
    builder, monkeypatch, capsys
) -> None:
    batches = _Batches()
    monkeypatch.setattr(builder, "_aca_2024_batch", batches)
    frame = _frame(stayers=False)
    assert _yes_ids(frame) == {BUYER}

    result, record = builder._with_aca_2024_unchanged(
        frame, maximum_microsim_batch_size=None
    )

    assert result is frame
    assert batches.units == []
    assert record["tax_units_given_a_yes"] == record["tax_units_set_back_to_no"] == 0
    assert "0 tax units hold a yes; 0 were set back" in capsys.readouterr().out
    changes = builder._aca_2024_changes(frame, maximum_microsim_batch_size=None)
    assert changes.empty and changes.index.name == "tax_unit_id"


# ---------------------------------------------------------------------------
# One batch
# ---------------------------------------------------------------------------


class _Engine:
    """A stand-in for a batch's engine, with what it was asked for. Its answer
    is the number of the question. ``aggregate`` says whether it worked out a
    total over the whole population, which one batch can't do."""

    def __init__(self, frame: Frame, aggregate: bool) -> None:
        self.dataset = frame
        self.aggregate = aggregate
        self.asked: list[tuple[str, int, str | None]] = []

    def calculate(self, name, *, period, map_to=None) -> np.ndarray:
        self.asked.append((name, period, map_to))
        return np.full(self.dataset.n("tax_unit"), float(len(self.asked)))

    def get_holder(self, _variable) -> SimpleNamespace:
        periods = [2024] if self.aggregate else []
        return SimpleNamespace(get_known_periods=lambda: periods)


@pytest.mark.parametrize("aggregate", [False, True])
def test_a_batch_engine_is_asked_about_2024_checked_and_released(
    builder, monkeypatch, aggregate: bool
) -> None:
    engines: list[_Engine] = []

    def build(frame: Frame) -> _Engine:
        engines.append(_Engine(frame, aggregate))
        return engines[-1]

    monkeypatch.setattr(builder, "_input_batch_engine", build)
    frame = _frame()
    options = {"batch": 1, "batches": 2, "refuse_population_aggregates": True}

    if aggregate:
        with pytest.raises(ValueError, match="2024 comparison.*not batch-invariant"):
            builder._aca_2024_batch(frame, **options)
    else:
        table = builder._aca_2024_batch(frame, **options)
        ids = frame.table("tax_unit")["tax_unit_id"].tolist()
        assert table["tax_unit_id"].tolist() == ids
        variables = list(builder._ACA_2024_VARIABLES)
        assert table[variables].drop_duplicates().to_numpy().tolist() == [[1, 2, 3, 4]]

    (engine,) = engines
    assert engine.asked == [
        (variable, 2024, "tax_unit") for variable in builder._ACA_2024_VARIABLES
    ]
    # Released: the engine no longer holds the batch.
    assert engine.dataset is None


# ---------------------------------------------------------------------------
# The other-health-insurance stage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stayers", [True, False])
def test_the_premium_stage_never_sees_a_stayers_yes(
    builder, monkeypatch, stayers: bool
) -> None:
    """A stayer that has lost its credit would be billed the full premium for
    its yes, and the stage's forest would carry that to people in other units.
    So the stage gets only the buyer's yes, and every yes comes back after."""

    given: list[tuple[set[int], dict[str, object]]] = []

    def stage(frame: Frame, **options: object) -> Frame:
        given.append((_yes_ids(frame), options))
        premiums = np.arange(7, dtype=np.float64)
        return frame.with_columns("person", other_health_insurance_premiums=premiums)

    monkeypatch.setattr(builder, "with_us_other_health_insurance_inputs", stage)
    frame = _frame(stayers=stayers)
    options = {"seed": 3, "time_period": 2024}

    result = builder._with_other_health_insurance_without_stayers(frame, **options)

    assert given == [({BUYER}, options)]
    pd.testing.assert_frame_equal(result.table("tax_unit"), frame.table("tax_unit"))
    # What the stage wrote is there, and the input frame is as it was.
    person = result.table("person")
    assert person["other_health_insurance_premiums"].tolist() == list(range(7))
    pd.testing.assert_frame_equal(
        person.drop(columns="other_health_insurance_premiums"), frame.table("person")
    )
    pd.testing.assert_frame_equal(
        frame.table("tax_unit"), _frame(stayers=stayers).table("tax_unit")
    )


# ---------------------------------------------------------------------------
# 13. Where _main compares
# ---------------------------------------------------------------------------


def _main_statements(builder) -> list[ast.stmt]:
    """``_main``'s own statements, in order."""

    (main,) = ast.parse(textwrap.dedent(inspect.getsource(builder._main))).body
    return main.body


def _calls(statement: ast.stmt, function: str, *arguments: str) -> bool:
    """Whether ``statement`` calls ``function`` with these first arguments."""

    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == function
        and [ast.unparse(given) for given in node.args[: len(arguments)]]
        == list(arguments)
        for node in ast.walk(statement)
    )


def _place(statements: list[ast.stmt], function: str, *arguments: str) -> int:
    """The one statement of ``_main`` that makes this call."""

    (place,) = [
        index
        for index, statement in enumerate(statements)
        if _calls(statement, function, *arguments)
    ]
    return place


def test_main_compares_before_the_fit(builder) -> None:
    statements = _main_statements(builder)
    place = _place(statements, "_with_aca_2024_unchanged", "base_frame")

    assert (
        _place(statements, "_with_aca_marketplace_source_outputs", "base_frame")
        < _place(statements, "_with_medicaid_take_up_outputs", "base_frame")
        < _place(statements, "_with_snap_state_take_up_outputs", "base_frame")
        < _place(
            statements, "_with_other_health_insurance_without_stayers", "base_frame"
        )
        < _place(statements, "_national_check", "'national.other_health_insurance'")
        < place
        < _place(statements, "_national_check", "'national.esi_premiums'")
        < _place(statements, "_staged_frame_sha256", "base_frame")
    )
    # _main never calls the premium stage itself: it would see the stayers' yes.
    assert not any(
        _calls(statement, "with_us_other_health_insurance_inputs")
        for statement in statements
    )
    # The frame the fit gets is the compared one, and the counts reach the
    # release's ACA take-up file.
    assert ast.unparse(statements[place]) == (
        "base_frame, aca_full_price_stayers = _with_aca_2024_unchanged(base_frame, "
        "maximum_microsim_batch_size=args.maximum_microsim_batch_size)"
    )
    assert ast.unparse(statements[place + 1]) == (
        "aca_take_up_diagnostics['full_price_stayers'] = aca_full_price_stayers"
    )


def _second_look(builder) -> ast.stmt:
    """The statement of ``_main`` that compares again on the export frame."""

    statements = _main_statements(builder)
    place = _place(statements, "_aca_2024_changes", "export_frame")
    (quarantine,) = [
        index
        for index, statement in enumerate(statements)
        if isinstance(statement, ast.If)
        and ast.unparse(statement.test) == "ssi_law_degraded"
    ]
    export_check = _place(
        statements, "_national_waiting_check", "'national.health_input_export'"
    )
    assert quarantine < place < export_check
    return statements[place]


def _run_second_look(
    builder, compare: Callable[..., pd.DataFrame], failures: list[str]
) -> dict[str, object]:
    """Run that statement alone, with ``compare`` for the comparison."""

    record: dict[str, object] = {"tax_units_given_a_yes": 4}
    names = {
        **vars(builder),
        "_aca_2024_changes": compare,
        "aca_full_price_stayers": record,
        "args": SimpleNamespace(maximum_microsim_batch_size=7),
        "early_terminal_gate_failures": failures,
        "export_frame": "the export frame",
    }
    statement = ast.Module(body=[_second_look(builder)], type_ignores=[])
    exec(compile(statement, "<_main>", "exec"), names)
    return record


@pytest.mark.parametrize("moved", [0, 2])
def test_the_second_look_holds_the_release_on_any_move(builder, moved: int) -> None:
    given = []

    def compare(frame, *, maximum_microsim_batch_size):
        given.append((frame, maximum_microsim_batch_size))
        return pd.DataFrame(index=range(moved))

    failures: list[str] = []
    record = _run_second_look(builder, compare, failures)

    assert given == [("the export frame", 7)]
    assert record == {
        "tax_units_given_a_yes": 4,
        "export_frame_tax_units_moved": moved,
    }
    assert len(failures) == (moved > 0)
    assert all("on the export frame, 2 tax units" in line for line in failures)


def test_a_second_look_that_crashes_keeps_the_earlier_failures(builder) -> None:
    def compare(frame, **_options):
        raise ValueError("no engine today")

    # Nothing is on record, so the build stops on the crash itself.
    with pytest.raises(ValueError, match="no engine today"):
        _run_second_look(builder, compare, [])

    failures = ["an earlier failure"]
    record = _run_second_look(builder, compare, failures)
    assert failures[0] == "an earlier failure"
    assert len(failures) == 2
    assert "crashed" in failures[1] and "no engine today" in failures[1]
    assert record["export_frame_tax_units_moved"] is None


def test_the_fixture_has_the_stayers_the_tests_name() -> None:
    units = _frame().table("tax_unit")
    stayers = us_aca_full_price_stayers(units)
    assert units.loc[stayers, "tax_unit_id"].tolist() == [
        NO_CREDIT,
        ENROLLMENT_MOVES,
        CREDIT_MOVES,
        MATCHES,
    ]
