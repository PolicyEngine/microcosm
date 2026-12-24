"""Tests split from packages/microcosm-build/tests/test_us_batched_target_materialization.py."""

# ruff: noqa: F403, F405
import dataclasses

from microcosm.build.us_runtime import with_us_esi_premium_inputs
from test_support.microcosm_build import us_batched_target_materialization as helpers
from test_support.microcosm_build.us_batched_target_materialization import *


def test_soi_filers_only_across_household_batches(monkeypatch) -> None:
    builder = _load_builder_module()
    frame = _nested_frame()
    # Unit 11 shares a household with non-filer 10. The engine owns the
    # filing decision, including credit and voluntary filing below threshold.
    required, credit, voluntary = 11, 20, 30
    frame = frame.with_columns(
        "tax_unit",
        would_file_taxes_voluntarily=frame.table("tax_unit")["tax_unit_id"].eq(
            voluntary
        ),
    )

    def record_value(variable, record_id):
        if variable == "files_return_for_aca_ptc":
            return record_id in (required, credit, voluntary)
        if variable == "adjusted_gross_income":
            return record_id * 1_000.0
        return _record_value(variable, record_id)

    monkeypatch.setattr(helpers, "_record_value", record_value)
    targets = (
        _soi("returns", "count"),
        _soi("under_20k", "count", agi_upper_bound="20000"),
        _soi("single", "count", filing_status="Single"),
        _soi("agi", "adjusted_gross_income"),
    )

    def materialize(batch_size):
        ledger = _install_fake_engine(builder, monkeypatch, reform_specs=())
        result, rows, _, _ = builder._materialize_target_frame_and_rows(
            frame, targets, maximum_microsim_batch_size=batch_size
        )
        return _household_with_target_rows(result, rows), ledger

    whole, whole_ledger = materialize(None)
    np.testing.assert_array_equal(whole["returns"], [1, 1, 1, 0, 0])
    np.testing.assert_array_equal(whole["under_20k"], [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(whole["single"], [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(whole["agi"], [11_000, 20_000, 30_000, 0, 0])
    batched, batch_ledger = materialize(2)
    pd.testing.assert_frame_equal(batched, whole, check_exact=True)
    for simulation in whole_ledger.simulations + batch_ledger.simulations:
        assert simulation.known["files_return_for_aca_ptc"] == [str(builder.PERIOD)]


@pytest.mark.parametrize(
    "missing",
    ["files_return_for_aca_ptc", "would_file_taxes_voluntarily", *helpers.ACA_INPUTS],
)
def test_soi_filers_require_engine_and_input(monkeypatch, missing) -> None:
    builder = _load_builder_module()
    frame = _nested_frame()
    if missing == "files_return_for_aca_ptc":
        monkeypatch.delitem(_VARIABLE_ENTITIES, missing)
    else:
        frame = frame.replace_tables(
            tax_unit=frame.table("tax_unit").drop(columns=missing)
        )
    _install_fake_engine(builder, monkeypatch, reform_specs=())
    with pytest.raises(RuntimeError, match=rf"{missing}.*#1644"):
        builder._materialize_target_frame_and_rows(frame, (_soi("returns", "count"),))


def test_soi_filers_read_a_file_built_before_the_aca_price_response(
    monkeypatch,
) -> None:
    """Certification scores the national release's current build, which can
    predate the price response: with none of its inputs, the engine reads the
    stored take-up flag. The check names the columns the take-up stage writes."""
    from microcosm.build.us_runtime.aca_take_up import (
        US_ACA_PRICE_RESPONSE_OUTPUT_COLUMNS,
    )
    from microcosm.data.us_engine_variables import ACA_PRICE_RESPONSE_INPUTS

    assert ACA_PRICE_RESPONSE_INPUTS == US_ACA_PRICE_RESPONSE_OUTPUT_COLUMNS
    builder = _load_builder_module()
    frame = _nested_frame()
    older = frame.replace_tables(
        tax_unit=frame.table("tax_unit").drop(columns=[*ACA_PRICE_RESPONSE_INPUTS])
    )
    _install_fake_engine(builder, monkeypatch, reform_specs=())
    target = _soi("returns", "count")
    now, before = (
        _household_with_target_rows(
            *builder._materialize_target_frame_and_rows(one, (target,))[:2]
        )[target.measure]
        for one in (frame, older)
    )
    assert now.gt(0).any()
    pd.testing.assert_series_equal(now, before)


@pytest.mark.parametrize("batch_size", [1, 2, 3, 0])
def test_batched_base_simulation_matches_unbatched_target_frame(
    monkeypatch, batch_size
) -> None:
    """Identical target rows, row order and target frame at every batch size."""

    builder = _load_builder_module()
    frame = _nested_frame()
    unbatched, unbatched_rows, unbatched_registry, unbatched_compilation, _ = (
        _materialize(builder, monkeypatch, frame, None)
    )
    batched, batched_rows, batched_registry, batched_compilation, _ = _materialize(
        builder, monkeypatch, frame, batch_size
    )

    # Every declared target materialized, so the comparison covers every
    # branch of the base simulation rather than an empty surface.
    assert unbatched_compilation["dropped_target_names"] == []
    unbatched_household = _household_with_target_rows(unbatched, unbatched_rows)
    assert set(spec.measure for spec in _TARGETS) <= set(unbatched_household)
    # The fixture exercises non-trivial values, not rows of zeros.
    for spec in _TARGETS:
        assert unbatched_household[spec.measure].to_numpy().any(), spec.measure

    assert batched_rows.row_names == unbatched_rows.row_names
    np.testing.assert_array_equal(batched_rows.record_ids, unbatched_rows.record_ids)
    for part in ("indptr", "indices", "data"):
        assert (
            getattr(batched_rows.matrix, part).tobytes()
            == getattr(unbatched_rows.matrix, part).tobytes()
        ), part
    for entity in frame.entities:
        pd.testing.assert_frame_equal(
            batched.table(entity), unbatched.table(entity), check_exact=True
        )
    np.testing.assert_array_equal(
        batched.weights_for("household").values,
        unbatched.weights_for("household").values,
    )
    assert batched_registry.version == unbatched_registry.version
    assert (
        batched_compilation["dropped_target_names"]
        == unbatched_compilation["dropped_target_names"]
    )


def test_batched_base_simulation_reproduces_the_hand_computed_columns(
    monkeypatch,
) -> None:
    """Spot-check that the batched values are the right numbers, not only
    equal to the unbatched ones. Household 4 has three tax units (a single, a
    joint and a head-of-household filer) and two SPM units."""

    builder = _load_builder_module()
    target_frame, target_rows, _, _, _ = _materialize(
        builder, monkeypatch, _nested_frame(), 1
    )
    household = _household_with_target_rows(target_frame, target_rows).set_index(
        "household_id"
    )

    tax_units = (40, 41, 42)
    expected_income_tax = sum(_record_value("income_tax", id_) for id_ in tax_units)
    assert household.loc[4, "income_tax"] == expected_income_tax
    assert household.loc[4, "jct_mock_credit"] == sum(
        10.0 * (id_ % 7) for id_ in tax_units
    )
    expected_agi = sum(_record_value("adjusted_gross_income", id_) for id_ in tax_units)
    assert household.loc[4, "agi_amount"] == expected_agi
    # MD is neither CA nor NY: the state-sliced rows are zero there.
    assert household.loc[4, "ca_state_income_tax"] == 0.0
    assert household.loc[4, "ny_snap"] == 0.0
    assert household.loc[2, "ny_snap"] == _record_value("snap", 200)
    assert household.loc[1, "ca_state_income_tax"] == sum(
        _record_value("state_income_tax", id_) for id_ in (10, 11)
    )
    persons = [row for row in _PERSONS if row[1] == 4]
    assert household.loc[4, "pop_under_18"] == sum(
        _record_value("age", row[0]) < 18 for row in persons
    )


@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_batched_base_engines_partition_the_pool_and_are_released(
    monkeypatch, batch_size
) -> None:
    builder = _load_builder_module()
    frame = _nested_frame()
    household_ids = tuple(
        int(value) for value in frame.table("household")["household_id"]
    )
    _, _, _, compilation, ledger = _materialize(builder, monkeypatch, frame, batch_size)

    base = [entry for entry in ledger.constructions if entry["reform"] is None]
    reform = [entry for entry in ledger.constructions if entry["reform"] is not None]
    expected_batches = -(-len(household_ids) // batch_size)
    # The base simulation and the JCT family use the same partition: disjoint,
    # contiguous, in pool order, never larger than the batch size.
    for constructions in (base, reform):
        assert len(constructions) == expected_batches
        assert all(len(entry["households"]) <= batch_size for entry in constructions)
        assert (
            tuple(id_ for entry in constructions for id_ in entry["households"])
            == household_ids
        )
    # microcosm#456: each engine is released before the next is built, and
    # none survives the materializer.
    assert [entry["alive_before"] for entry in ledger.constructions] == [0] * len(
        ledger.constructions
    )
    assert all(simulation.dataset is None for simulation in ledger.simulations)
    # One metadata system plus one reform system for the family, never one
    # per batch.
    assert [system.reform for system in ledger.reform_systems] == [
        None,
        "mock_credit",
    ]

    assert compilation["target_materialization_batching"] == {
        "method": "household_position_batches",
        "maximum_microsim_batch_size": batch_size,
        "households": len(household_ids),
        "batches": expected_batches,
        "largest_batch_households": min(batch_size, len(household_ids)),
        "base_household_columns": compilation["target_materialization_batching"][
            "base_household_columns"
        ],
        "group_nesting_verified": True,
        "population_aggregate_guard_armed": True,
        "population_aggregate_variables_checked": list(
            builder.US_POPULATION_AGGREGATE_VARIABLES
        ),
        "jct_reform_families_simulated": 1,
    }
    # Every target column but the JCT row and the base-table input, plus the
    # two formula helpers the JCT subtraction and state rows read.
    base_columns = {spec.measure for spec in _TARGETS} - {
        "jct_mock_credit",
        "household_input",
    }
    base_columns |= {"income_tax", "state_income_tax"}
    assert compilation["target_materialization_batching"][
        "base_household_columns"
    ] == len(base_columns)


@pytest.mark.parametrize("batch_size", [None, 0, 5, 50])
def test_unbatched_base_simulation_runs_once_over_the_whole_frame(
    monkeypatch, batch_size
) -> None:
    builder = _load_builder_module()
    frame = _nested_frame()
    _, _, _, compilation, ledger = _materialize(builder, monkeypatch, frame, batch_size)

    base = [entry for entry in ledger.constructions if entry["reform"] is None]
    assert len(base) == 1
    assert len(base[0]["households"]) == frame.n("household")
    receipt = compilation["target_materialization_batching"]
    assert receipt["batches"] == 1
    assert receipt["largest_batch_households"] == frame.n("household")
    assert receipt["group_nesting_verified"] is False
    assert receipt["population_aggregate_guard_armed"] is False
    assert receipt["population_aggregate_variables_checked"] == []


@pytest.mark.parametrize(
    ("person_index", "crossing_person", "crossing_unit"),
    [
        # Person 5 (household 3, second batch) joins household 2's marital
        # unit 20000 (first batch): the group straddles the batch boundary,
        # and each batch on its own still nests. Only a pool-wide check
        # refuses it.
        pytest.param(4, (5, 3, 30, 300, 3000, 20000), 20000, id="across-batches"),
        # Person 4 (household 2) joins household 1's marital unit 10001;
        # both households sit in the first batch.
        pytest.param(3, (4, 2, 20, 200, 2000, 10001), 10001, id="within-a-batch"),
    ],
)
def test_batched_base_simulation_refuses_groups_that_cross_households(
    monkeypatch, person_index, crossing_person, crossing_unit
) -> None:
    """A group split across two batches would be simulated twice, each time
    with part of its members. Batching refuses it before building an engine."""

    builder = _load_builder_module()
    crossing = list(_PERSONS)
    crossing[person_index] = crossing_person
    frame = _nested_frame(tuple(crossing))
    ledger = _install_fake_engine(builder, monkeypatch, reform_specs=_REFORMS)

    with pytest.raises(
        ValueError,
        match=rf"marital_unit units must be nested .*\[{crossing_unit}\]",
    ):
        builder._materialize_target_frame_and_rows(
            frame, _TARGETS, maximum_microsim_batch_size=2
        )
    assert ledger.constructions == []


@pytest.mark.parametrize("claiming_tax_unit_id", [20, 50, 999])
def test_batched_base_simulation_refuses_nonlocal_claiming_tax_units(
    monkeypatch, claiming_tax_unit_id
) -> None:
    builder = _load_builder_module()
    frame = _nested_frame()
    person = frame.table("person").copy()
    person["medicaid_claiming_tax_unit_id"] = 0
    person.loc[0, "medicaid_claiming_tax_unit_id"] = claiming_tax_unit_id
    frame = Frame(
        {
            entity: person if entity == "person" else frame.table(entity)
            for entity in frame.entities
        },
        US_SCHEMA,
        {"household": frame.weights_for("household")},
    )
    ledger = _install_fake_engine(builder, monkeypatch, reform_specs=())
    with pytest.raises(ValueError, match="medicaid_claiming_tax_unit_id.*household"):
        builder._materialize_target_frame_and_rows(
            frame, _AGGREGATE_PROBE_TARGETS, maximum_microsim_batch_size=2
        )
    assert ledger.constructions == []


@pytest.mark.parametrize("claiming_tax_unit_id", [0, 10, 11])
def test_batched_base_simulation_allows_household_local_claiming_tax_units(
    monkeypatch, claiming_tax_unit_id
) -> None:
    builder = _load_builder_module()
    frame = _nested_frame()
    person = frame.table("person").copy()
    person["medicaid_claiming_tax_unit_id"] = 0
    person.loc[0, "medicaid_claiming_tax_unit_id"] = claiming_tax_unit_id
    frame = Frame(
        {
            entity: person if entity == "person" else frame.table(entity)
            for entity in frame.entities
        },
        US_SCHEMA,
        {"household": frame.weights_for("household")},
    )
    ledger = _install_fake_engine(builder, monkeypatch, reform_specs=())
    _, _, _, compilation = builder._materialize_target_frame_and_rows(
        frame, _AGGREGATE_PROBE_TARGETS, maximum_microsim_batch_size=2
    )
    assert len(ledger.constructions) == 3
    assert compilation["target_materialization_population_aggregate_guard"] == {
        "armed": True,
        "population_aggregate_variables_checked": list(
            builder.US_POPULATION_AGGREGATE_VARIABLES
        ),
    }


def test_batched_base_simulation_refuses_each_population_aggregate(
    monkeypatch,
) -> None:
    """A batch engine that computed any listed population aggregate is
    refused, and released, at the first batch; one simulation over the whole
    pool computes the same formulas without refusal."""

    builder = _load_builder_module()
    assert builder.US_POPULATION_AGGREGATE_VARIABLES == (
        "household_income_decile",
        "medicaid_slcsp_relative_cost_index",
        "medicaid_slcsp_state_average_cost_index",
        "medicaid_slcsp_state_denominator",
        "spm_unit_income_decile",
    )
    for aggregate in builder.US_POPULATION_AGGREGATE_VARIABLES:
        ledger = _install_fake_engine(
            builder,
            monkeypatch,
            reform_specs=(),
            aggregate_reads={"aggregate_probe": (aggregate,)},
        )
        with pytest.raises(
            ValueError,
            match=(
                "Target materialization is not batch-invariant: the "
                rf"engine for household batch 1/3 computed {aggregate}@"
                rf"{builder.PERIOD}\. .*unbatched.*one slice or chunk"
            ),
        ):
            builder._materialize_target_frame_and_rows(
                _nested_frame(),
                _AGGREGATE_PROBE_TARGETS,
                maximum_microsim_batch_size=2,
            )
        assert len(ledger.constructions) == 1, aggregate
        assert all(simulation.dataset is None for simulation in ledger.simulations)

        _, target_rows, _, compilation = builder._materialize_target_frame_and_rows(
            _nested_frame(),
            _AGGREGATE_PROBE_TARGETS,
            maximum_microsim_batch_size=None,
        )
        assert compilation["dropped_target_names"] == []
        assert "aggregate_probe_total" in target_rows
        assert ledger.simulations[-1].known[aggregate] == [str(builder.PERIOD)]
        receipt = compilation["target_materialization_batching"]
        assert receipt["batches"] == 1
        assert receipt["population_aggregate_guard_armed"] is False
        assert receipt["population_aggregate_variables_checked"] == []


def test_batched_base_simulation_refuses_an_aggregate_first_reached_in_last_batch(
    monkeypatch,
) -> None:
    builder = _load_builder_module()
    ledger = _install_fake_engine(
        builder,
        monkeypatch,
        reform_specs=(),
        aggregate_reads={"aggregate_probe": ("medicaid_slcsp_state_denominator",)},
        aggregate_household=5,
    )
    with pytest.raises(
        ValueError,
        match=r"household batch 3/3 computed medicaid_slcsp_state_denominator@",
    ):
        builder._materialize_target_frame_and_rows(
            _nested_frame(), _AGGREGATE_PROBE_TARGETS, maximum_microsim_batch_size=2
        )
    assert len(ledger.constructions) == 3
    assert all(simulation.dataset is None for simulation in ledger.simulations)


@pytest.mark.parametrize("branch_depth", [1, 2])
@pytest.mark.parametrize("clone_branches", [False, True, "rebind"])
def test_batched_base_simulation_reads_aggregates_held_by_live_branches(
    monkeypatch, branch_depth, clone_branches
) -> None:
    builder = _load_builder_module()
    _install_fake_engine(
        builder,
        monkeypatch,
        reform_specs=(),
        aggregate_reads={"aggregate_probe": ("spm_unit_income_decile",)},
        aggregate_branch="/".join(f"branch_{depth}" for depth in range(branch_depth)),
        clone_branches=clone_branches,
    )
    with pytest.raises(ValueError, match=r"computed spm_unit_income_decile@"):
        builder._materialize_target_frame_and_rows(
            _nested_frame(), _AGGREGATE_PROBE_TARGETS, maximum_microsim_batch_size=2
        )


@pytest.mark.parametrize("clone_branches", [False, True, "rebind"])
def test_batched_base_simulation_reads_aggregates_held_by_deleted_branches(
    monkeypatch, clone_branches
) -> None:
    builder = _load_builder_module()
    ledger = _install_fake_engine(
        builder,
        monkeypatch,
        reform_specs=(),
        aggregate_reads={"aggregate_probe": ("spm_unit_income_decile",)},
        aggregate_branch="temporary_parent/temporary_child",
        aggregate_delete_branch=True,
        clone_branches=clone_branches,
    )
    with pytest.raises(ValueError, match=r"computed spm_unit_income_decile@"):
        builder._materialize_target_frame_and_rows(
            _nested_frame(), _AGGREGATE_PROBE_TARGETS, maximum_microsim_batch_size=2
        )
    assert ledger.simulations[0].branches == {}
    assert ledger.simulations[0].dataset is None


def test_batched_base_simulation_refuses_a_stored_aggregate_input(
    monkeypatch,
) -> None:
    """Any known period is refused, including values present at construction."""

    builder = _load_builder_module()
    ledger = _install_fake_engine(
        builder,
        monkeypatch,
        reform_specs=(),
        stored_inputs={"household_income_decile": (str(builder.PERIOD),)},
    )
    with pytest.raises(ValueError, match=r"computed household_income_decile@"):
        builder._materialize_target_frame_and_rows(
            _nested_frame(), _AGGREGATE_PROBE_TARGETS, maximum_microsim_batch_size=2
        )
    assert len(ledger.constructions) == 1
    assert all(simulation.dataset is None for simulation in ledger.simulations)


@pytest.mark.parametrize("clone_branches", [True, "rebind"])
def test_branch_hook_retains_branches_under_both_core_clone_behaviours(
    clone_branches,
) -> None:
    """Core 3.32's clone copies the parent's bound get_branch wrapper; core
    3.36's binds it to the copy (microcosm#1676). Either way every branch is
    retained, each branch's own branches are too, and the originals return."""

    builder = _load_builder_module()
    simulation = _FakeHolders()
    simulation.clone_branches = clone_branches
    with builder.record_engine_branches(simulation):
        child = simulation.get_branch("child")
        grandchild = child.get_branch("grandchild")
        retained = simulation._target_materialization_branches
        assert [id(item) for item in retained] == [
            id(simulation),
            id(child),
            id(grandchild),
        ]
        assert child.get_branch.__self__ is child
    assert "get_branch" not in vars(simulation)
    assert "get_branch" not in vars(child)
    assert "_target_materialization_branches" not in vars(simulation)


def test_branch_hook_refuses_a_simulation_copied_outside_get_branch() -> None:
    """A copy made outside get_branch carries the wrapper, bound to the copy
    as core 3.36's clone binds it, but was never recorded: its get_branch
    refuses rather than make a branch nothing retains."""

    builder = _load_builder_module()
    simulation = _FakeHolders()
    with builder.record_engine_branches(simulation):
        stray = _rebinding_copy(simulation)
        with pytest.raises(RuntimeError, match=r"was not recorded"):
            stray.get_branch("branch")
    assert "get_branch" not in vars(simulation)


@pytest.mark.parametrize("clone_branches", [True, "rebind"])
def test_batched_reform_simulation_refuses_population_aggregates(
    monkeypatch, clone_branches
) -> None:
    builder = _load_builder_module()
    ledger = _install_fake_engine(
        builder,
        monkeypatch,
        reform_specs=_REFORMS,
        aggregate_reads={"income_tax": ("medicaid_slcsp_state_denominator",)},
        aggregate_branch="temporary_parent/temporary_child",
        aggregate_delete_branch=True,
        aggregate_reform_only=True,
        clone_branches=clone_branches,
    )
    # The Medicaid denominator is also a baseline-branch reader; this matches
    # the population-aggregate refusal's own message, which comes first.
    with pytest.raises(
        ValueError,
        match=(
            r"is not batch-invariant: the engine for household batch \d+/\d+ "
            r"computed medicaid_slcsp_state_denominator@"
        ),
    ):
        builder._materialize_target_frame_and_rows(
            _nested_frame(), _TARGETS, maximum_microsim_batch_size=2
        )
    assert sum(entry["reform"] is None for entry in ledger.constructions) == 3
    assert sum(entry["reform"] is not None for entry in ledger.constructions) == 1
    assert all(simulation.dataset is None for simulation in ledger.simulations)


@pytest.mark.parametrize("batch_size", [None, 2])
def test_jct_reform_engines_get_the_family_system_alone(
    monkeypatch, batch_size
) -> None:
    """Each JCT batch engine gets the family's reform system and no ``reform=``.

    Given both, policyengine-us 2.2.1 clones the supplied system for every
    batch and adds a ``baseline`` branch. The family system's
    behavioral-response parameters are compared once, before its first
    engine, with the engine's shared baseline system."""

    builder = _load_builder_module()
    _, _, _, _, ledger = _materialize(builder, monkeypatch, _nested_frame(), batch_size)

    family_system = ledger.reform_systems[1]
    assert family_system.reform == "mock_credit"
    reform_constructions = [
        entry for entry in ledger.constructions if entry["reform"] is not None
    ]
    assert len(reform_constructions) == (1 if batch_size is None else 3)
    for entry in reform_constructions:
        assert entry["reform_argument"] is None
        assert entry["tax_benefit_system"] is family_system
    assert not any(entry["baseline_branch"] for entry in ledger.constructions)
    assert ledger.behavioral_response_checks == [
        (family_system, ledger.shared_baseline_system, builder.PERIOD)
    ]


@pytest.mark.parametrize("batch_size", [None, 2])
@pytest.mark.parametrize(
    ("branch", "delete_branch"),
    [
        pytest.param(None, False, id="root-engine"),
        pytest.param("temporary_parent/temporary_child", True, id="deleted-branch"),
    ],
)
def test_jct_reform_batches_refuse_baseline_branch_readers(
    monkeypatch, batch_size, branch, delete_branch
) -> None:
    """A JCT batch engine refuses a formula that reads the ``baseline`` branch.

    It carries none, at every batch count, so the refusal does not depend on
    the population-aggregate refusal being on, and it reads branches a formula
    created and deleted again. The first reform engine refuses, and every
    engine is released."""

    builder = _load_builder_module()
    for reader in builder.POST_EXPORT_BASELINE_BRANCH_READERS:
        ledger = _install_fake_engine(
            builder,
            monkeypatch,
            reform_specs=_REFORMS,
            aggregate_reads={"income_tax": (reader,)},
            aggregate_branch=branch,
            aggregate_delete_branch=delete_branch,
            aggregate_reform_only=True,
        )
        with pytest.raises(
            ValueError, match=rf"computed {reader}@{builder.PERIOD}"
        ) as raised:
            builder._materialize_target_frame_and_rows(
                _nested_frame(), _TARGETS, maximum_microsim_batch_size=batch_size
            )
        if (
            batch_size is None
            or reader not in builder.US_POPULATION_AGGREGATE_VARIABLES
        ):
            # Otherwise the population-aggregate refusal names it first.
            assert "jct_mock_credit" in str(raised.value), reader
            assert "baseline branch" in str(raised.value), reader
        reform_engines = [
            simulation for simulation in ledger.simulations if simulation.reform
        ]
        assert len(reform_engines) == 1, reader
        assert all(simulation.dataset is None for simulation in ledger.simulations), (
            reader
        )


def test_jct_reform_refuses_moved_behavioral_responses_before_its_engines(
    monkeypatch,
) -> None:
    """A JCT reform system that sets a behavioral-response parameter off
    baseline is refused before any of its batch engines is built: those
    engines carry no ``baseline`` branch, so policyengine-us would score the
    response as zero."""

    builder = _load_builder_module()
    moved = "gov.simulation.labor_supply_responses.elasticities.income"
    ledger = _install_fake_engine(
        builder,
        monkeypatch,
        reform_specs=_REFORMS,
        moved_behavioral_response_parameters=(moved,),
    )
    with pytest.raises(
        ValueError,
        match=rf"jct_mock_credit.* off baseline at {builder.PERIOD}: {re.escape(moved)}\.",
    ):
        builder._materialize_target_frame_and_rows(
            _nested_frame(), _TARGETS, maximum_microsim_batch_size=2
        )
    assert [entry for entry in ledger.constructions if entry["reform"]] == []
    assert ledger.behavioral_response_checks == [
        (ledger.reform_systems[1], ledger.shared_baseline_system, builder.PERIOD)
    ]
    assert all(simulation.dataset is None for simulation in ledger.simulations)


@pytest.mark.parametrize(
    ("target", "wrap", "message"),
    [
        (
            "select_households_by_position",
            # Each batch is handed the next batch's households.
            lambda real: lambda frame, positions: real(frame, positions + 1),
            "does not carry exactly its households in pool order",
        ),
        (
            "_base_simulation_household_columns",
            _second_batch_drops_a_column,
            "different column sets or orders",
        ),
        (
            "_base_simulation_household_columns",
            _one_value_short,
            "has shape",
        ),
    ],
)
def test_batched_base_simulation_refuses_batches_it_cannot_place(
    monkeypatch, target, wrap, message
) -> None:
    """The loop places batch values by pool position, so it refuses a batch
    whose households, columns or lengths do not line up with that position."""

    builder = _load_builder_module()
    _install_fake_engine(builder, monkeypatch, reform_specs=_REFORMS)
    monkeypatch.setattr(builder, target, wrap(getattr(builder, target)))

    with pytest.raises(RuntimeError, match=message):
        builder._materialize_target_frame_and_rows(
            _nested_frame(), _TARGETS, maximum_microsim_batch_size=2
        )


def test_checkpoint_round_trip_keeps_the_batching_receipt(
    monkeypatch, tmp_path
) -> None:
    builder = _load_builder_module()
    frame = _nested_frame()
    ledger = _install_fake_engine(builder, monkeypatch, reform_specs=_REFORMS)
    identity = {
        "kind": "fixture",
        "materializer_version": builder.TARGET_FRAME_CHECKPOINT_MATERIALIZER_VERSION,
    }
    path = tmp_path / "target_frame_checkpoint.h5"

    target_frame, _, _, compilation = builder._load_or_materialize_target_frame(
        frame,
        _TARGETS,
        target_frame_checkpoint_path=path,
        target_frame_checkpoint_identity=identity,
        target_frame_checkpoint_build_commit="a" * 40,
        maximum_microsim_batch_size=2,
    )
    assert compilation["materializer_version"] == identity["materializer_version"]
    assert compilation["target_frame_checkpoint"]["status"] == "miss_written"
    receipt = compilation["target_materialization_batching"]
    assert receipt["batches"] == 3
    engines_after_miss = len(ledger.constructions)

    reloaded, _, _, reloaded_compilation = builder._load_or_materialize_target_frame(
        frame,
        _TARGETS,
        target_frame_checkpoint_path=path,
        target_frame_checkpoint_identity=identity,
        target_frame_checkpoint_build_commit="b" * 40,
        maximum_microsim_batch_size=2,
    )
    assert (
        reloaded_compilation["materializer_version"] == identity["materializer_version"]
    )
    checkpoint = reloaded_compilation["target_frame_checkpoint"]
    assert checkpoint["status"] == "hit"
    # microcosm#1018: the hit names the commit that wrote the checkpoint,
    # beside the batching receipt it restores.
    assert checkpoint["source_build_commit"] == "a" * 40
    # The hit runs no engine and says so; the writing run's receipt survives
    # in the stored compilation.
    assert len(ledger.constructions) == engines_after_miss
    assert reloaded_compilation["target_materialization_batching"] == {
        "status": "skipped_target_frame_checkpoint_hit"
    }
    assert checkpoint["stored_compilation"]["target_materialization_batching"] == (
        receipt
    )
    # The hit holds the staged tables: the target values are in its rows.
    for entity in frame.entities:
        pd.testing.assert_frame_equal(
            reloaded.table(entity), frame.table(entity), check_exact=True
        )
    np.testing.assert_array_equal(
        reloaded.weights_for("household").values,
        target_frame.weights_for("household").values,
    )


#: The raw ASEC fields of a person with no policy, a worker's policy and a
#: retiree's, each policy paid in part by the employer.
_NO_POLICY = {
    "NOW_OWNGRP": 2,
    "NOW_HIPAID": 0,
    "NOW_GRPFTYP": 0,
    "NOW_GRPFTYP2": 0,
    "PEMLR": 7,
    "NOEMP": 0,
    "PEIO1COW": 0,
}
_WORKER_POLICY = {
    "NOW_OWNGRP": 1,
    "NOW_HIPAID": 2,
    "NOW_GRPFTYP": 2,
    "NOW_GRPFTYP2": 3,
    "PEMLR": 1,
    "NOEMP": 6,
    "PEIO1COW": 4,
}
_RETIREE_POLICY = {**_WORKER_POLICY, "PEMLR": 5, "NOEMP": 0, "PEIO1COW": 0}


def _employer_premium_frame() -> Frame:
    """The nested frame after the premium stage. Households 1 and 2 hold a
    worker's policy each. Household 4 holds a retiree's and no worker's, and
    so does the batch of households 3 and 4."""

    policies = {
        1: _WORKER_POLICY,
        3: _RETIREE_POLICY,
        4: _WORKER_POLICY,
        8: _RETIREE_POLICY,
    }
    frame = _nested_frame()
    people = frame.table("person")["person_id"]
    frame = frame.with_columns(
        "person",
        **{
            column: np.asarray(
                [policies.get(int(person), _NO_POLICY)[column] for person in people]
            )
            for column in _NO_POLICY
        },
    )
    return with_us_esi_premium_inputs(frame, seed=0, time_period=2024)


def _employer_premium_target(builder) -> TargetSpec:
    return _spec(
        "employer_premiums",
        "bea",
        {
            "materializer": builder.ESI_ANCHOR_UNIVERSE_MATERIALIZER,
            "measure_mode": "sum",
        },
    )


@pytest.mark.parametrize("batch_size", [None, 1, 2])
def test_the_employer_premium_row_sums_to_the_total_the_gate_reports(
    monkeypatch, batch_size
) -> None:
    """microcosm#2345: the target's row and the anchor gate give one total, at
    the design weights and at others, whatever the household batches."""

    builder = _load_builder_module()
    _install_fake_engine(builder, monkeypatch, reform_specs=())
    frame = _employer_premium_frame()
    result, rows, registry, compilation = builder._materialize_target_frame_and_rows(
        frame,
        (_soi("returns", "count"), _employer_premium_target(builder)),
        maximum_microsim_batch_size=batch_size,
    )

    assert compilation["dropped_target_names"] == []
    assert [spec.name for spec in registry.specs] == ["returns", "employer_premiums"]
    row = _household_with_target_rows(result, rows)["employer_premiums"].to_numpy()
    # Household 4 holds the retiree's policy: a share BEA counts, and no part
    # of the exported column.
    assert row[3] > 0
    column = frame.table("person")["employer_sponsored_insurance_premiums"]
    assert (
        column.to_numpy()[frame.table("person")["person_household_id"] == 4].sum() == 0
    )
    assert list(row[[2, 4]]) == [0.0, 0.0]
    design = frame.weights_for("household").values
    for weights in (design, np.asarray([3.0, 0.5, 9.0, 2.0, 1.0])):
        reweighted = Frame(
            {entity: frame.table(entity) for entity in frame.entities},
            US_SCHEMA,
            {"household": Weights(np.asarray(weights), WeightKind.DESIGN)},
        )
        gate = builder.us_esi_premiums_anchor_gate(reweighted, time_period=2024)
        assert float(np.asarray(weights) @ row) == pytest.approx(
            gate.details["anchor_universe_employer_total"], rel=1e-12
        )


@pytest.mark.parametrize(
    "missing", ["employer_sponsored_insurance_premiums", "NOW_OWNGRP"]
)
def test_a_frame_without_the_premium_columns_drops_the_employer_premium_target(
    monkeypatch, missing
) -> None:
    """The release tool refuses a dropped target, so none is lost unseen."""

    builder = _load_builder_module()
    _install_fake_engine(builder, monkeypatch, reform_specs=())
    frame = _employer_premium_frame()
    frame = frame.replace_tables(person=frame.table("person").drop(columns=[missing]))
    _, _, registry, compilation = builder._materialize_target_frame_and_rows(
        frame, (_soi("returns", "count"), _employer_premium_target(builder))
    )
    assert [spec.name for spec in registry.specs] == ["returns"]
    assert compilation["dropped_target_names"] == ["employer_premiums"]


def _run_the_waiver_block_of_main(builder, *, waived, target_specs, base_frame):
    """Run the release tool's own lines between the base's premium gate and
    target compilation: the evidence, and the block under
    ``--allow-esi-premium-gaps``. Returns the variables that they set."""

    main = next(
        node
        for node in ast.parse(Path(builder.__file__).read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "_main"
    )
    [start] = [
        index
        for index, node in enumerate(main.body)
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "esi_target_evidence"
    ]
    block = main.body[start + 1]
    assert isinstance(block, ast.If)
    assert ast.unparse(block.test) == "args.allow_esi_premium_gaps"
    gate = ast.unparse(main.body[start - 1])
    assert gate.startswith("esi_premiums_base_gate = _national_check(")
    compiled = next(
        node.lineno
        for node in ast.walk(main)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "_load_or_materialize_target_frame"
    )
    assert block.lineno < compiled
    names = {
        "args": SimpleNamespace(allow_esi_premium_gaps=waived),
        "target_specs": target_specs,
        "base_frame": base_frame,
        "active_target_registry": builder.TargetRegistry(target_specs, country="us"),
    }
    lines = ast.Module(body=main.body[start : start + 2], type_ignores=[])
    exec(compile(lines, builder.__file__, "exec"), vars(builder), names)
    return names


@pytest.mark.parametrize("waived", [False, True])
def test_a_base_that_gives_the_row_keeps_the_employer_premium_target(waived) -> None:
    """The waiver of a failed premium gate is no reason to drop the target."""

    builder = _load_builder_module()
    targets = (_soi("returns", "count"), _employer_premium_target(builder))
    # Fails the signal gate: one worker's premium is off the common multiple.
    frame = _employer_premium_frame()
    premium = frame.table("person")["employer_sponsored_insurance_premiums"].to_numpy()
    premium = np.where(np.arange(len(premium)) == 0, premium * 2, premium)
    frame = frame.with_columns("person", employer_sponsored_insurance_premiums=premium)
    assert not builder.us_esi_premiums_signal_gate(frame).passed

    names = _run_the_waiver_block_of_main(
        builder, waived=waived, target_specs=targets, base_frame=frame
    )
    assert names["target_specs"] == targets
    assert [spec.name for spec in names["active_target_registry"].specs] == [
        "returns",
        "employer_premiums",
    ]
    assert names["esi_target_evidence"] == {
        "in_calibration": ["employer_premiums"],
        "left_out": [],
        "reason": None,
    }


def test_a_waived_base_that_gives_no_row_leaves_the_employer_premium_target_out() -> (
    None
):
    """``--allow-esi-premium-gaps`` promises not to stop the build, so a base
    from before the premium stage calibrates without the target, and
    ``esi_premiums.json`` says so with the reason."""

    builder = _load_builder_module()
    targets = (_soi("returns", "count"), _employer_premium_target(builder))
    names = _run_the_waiver_block_of_main(
        builder, waived=True, target_specs=targets, base_frame=_nested_frame()
    )
    assert names["target_specs"] == targets[:1]
    assert [spec.name for spec in names["active_target_registry"].specs] == ["returns"]
    evidence = names["esi_target_evidence"]
    assert evidence["in_calibration"] == []
    assert evidence["left_out"] == ["employer_premiums"]
    assert "employer_sponsored_insurance_premiums" in evidence["reason"]
    # The evidence file carries it.
    written = [
        ast.unparse(value)
        for node in ast.walk(ast.parse(Path(builder.__file__).read_text()))
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values, strict=True)
        if isinstance(key, ast.Constant) and key.value == "calibration_target"
    ]
    assert written == ["esi_target_evidence"]


def test_an_unwaived_base_that_gives_no_row_keeps_the_target_to_stop_on_it() -> None:
    builder = _load_builder_module()
    targets = (_soi("returns", "count"), _employer_premium_target(builder))
    names = _run_the_waiver_block_of_main(
        builder, waived=False, target_specs=targets, base_frame=_nested_frame()
    )
    assert names["target_specs"] == targets
    assert names["esi_target_evidence"]["left_out"] == []


def _cache_identity(builder, kind: str = "fixture") -> dict[str, object]:
    return {
        "kind": kind,
        "materializer_version": builder.TARGET_FRAME_CHECKPOINT_MATERIALIZER_VERSION,
    }


def _load_through_cache(builder, frame, path, identity, commit):
    return builder._load_or_materialize_target_frame(
        frame,
        _TARGETS,
        target_frame_checkpoint_path=path,
        target_frame_checkpoint_identity=identity,
        target_frame_checkpoint_build_commit=commit,
        maximum_microsim_batch_size=2,
    )


def _assert_same_rows(rows, expected) -> None:
    assert rows.row_names == expected.row_names
    assert rows.record_ids.tobytes() == expected.record_ids.tobytes()
    for attribute in ("data", "indices", "indptr"):
        assert getattr(rows.matrix, attribute).tobytes() == (
            getattr(expected.matrix, attribute).tobytes()
        ), attribute


def test_target_cache_hit_gives_calibration_the_rows_and_matrix_of_the_miss(
    monkeypatch, tmp_path
) -> None:
    """A hit returns the rows the miss built, bit for bit, with the staged
    frame and the miss's registry, and the calibration kernel compiles from
    them the matrix it compiles from the columns target compilation computes,
    written into the target frame as it used to write them: the same targets
    skipped for NaN or infinite values, and the measure no row holds (an
    input column) read from the staged frame."""

    import h5py

    from microcosm.calibrate import (
        build_constraint_matrix,
        build_constraint_matrix_from_rows,
    )

    builder = _load_builder_module()
    frame = _nested_frame()
    ledger = _install_fake_engine(builder, monkeypatch, reform_specs=_REFORMS)
    monkeypatch.setattr(
        builder,
        "_base_simulation_household_columns",
        _with_non_finite_values(builder._base_simulation_household_columns),
    )
    # Installed after the non-finite values, so it records them too.
    computed = _record_computed_columns(builder, monkeypatch)
    identity = _cache_identity(builder)
    path = tmp_path / "target_frame_checkpoint.h5"

    miss_frame, miss_rows, miss_registry, miss = _load_through_cache(
        builder, frame, path, identity, "a" * 40
    )
    engines_after_miss = len(ledger.constructions)
    hit_frame, hit_rows, hit_registry, hit = _load_through_cache(
        builder, frame, path, identity, "b" * 40
    )

    assert miss["target_frame_checkpoint"]["status"] == "miss_written"
    assert miss["target_frame_checkpoint"]["replaced_file_schema_version"] is None
    assert hit["target_frame_checkpoint"]["status"] == "hit"
    assert len(ledger.constructions) == engines_after_miss
    with h5py.File(path, "r") as h5:
        assert set(h5) == {"rows", "weights"}
    _assert_same_rows(hit_rows, miss_rows)
    assert "household_input" not in hit_rows
    assert set(hit_frame.table("household").columns) == set(
        frame.table("household").columns
    )
    assert [spec.name for spec in hit_registry.specs] == [
        spec.name for spec in miss_registry.specs
    ]
    assert hit["dropped_target_names"] == miss["dropped_target_names"]
    targets = miss_registry.to_target_set()
    # The miss's target frame holds only the staged columns (tracker task
    # 2.4 · 4); the reference is the frame with the computed columns.
    from_columns = build_constraint_matrix(
        computed.column_target_frame(miss_frame), targets
    )
    assert {skip.target.name for skip in from_columns.skipped} == {
        "agi_amount",
        "ny_snap",
        "ctc_amount",
    }
    for target_frame, target_rows in ((miss_frame, miss_rows), (hit_frame, hit_rows)):
        from_rows = build_constraint_matrix_from_rows(
            target_frame, targets, target_rows
        )
        assert from_rows.names == from_columns.names
        assert [(skip.target.name, skip.reason) for skip in from_rows.skipped] == [
            (skip.target.name, skip.reason) for skip in from_columns.skipped
        ]
        assert from_rows.matrix.data.tobytes() == from_columns.matrix.data.tobytes()
        np.testing.assert_array_equal(
            from_rows.matrix.indices, from_columns.matrix.indices
        )
        np.testing.assert_array_equal(
            from_rows.matrix.indptr, from_columns.matrix.indptr
        )


def _write_file_in_another_schema(path, schema_version: int, identity) -> None:
    """A cache file as an earlier or later schema writes it: its layout is not
    this schema's, and its identity is the one the build looks for."""

    import json

    import h5py

    with h5py.File(path, "w") as h5:
        h5.attrs["schema_version"] = schema_version
        h5.attrs["identity_json"] = json.dumps(identity, sort_keys=True)
        h5.attrs["identity_sha256"] = "0" * 64
        h5.create_group("tables").create_group("household").create_dataset(
            "values", data=np.zeros(3)
        )


@pytest.mark.parametrize(
    "stored_schema_version", [1, 2, 4], ids=["schema 1", "schema 2", "schema 4"]
)
def test_target_cache_file_in_another_schema_is_recomputed_and_replaced(
    monkeypatch, tmp_path, stored_schema_version
) -> None:
    import h5py

    builder = _load_builder_module()
    frame = _nested_frame()
    ledger = _install_fake_engine(builder, monkeypatch, reform_specs=_REFORMS)
    identity = _cache_identity(builder)
    path = tmp_path / "target_frame_checkpoint.h5"
    _write_file_in_another_schema(path, stored_schema_version, identity)

    _, rows, _, compilation = _load_through_cache(
        builder, frame, path, identity, "a" * 40
    )

    checkpoint = compilation["target_frame_checkpoint"]
    assert checkpoint["status"] == "miss_written"
    assert checkpoint["replaced_file_schema_version"] == stored_schema_version
    assert len(ledger.constructions) > 0
    with h5py.File(path, "r") as h5:
        assert int(h5.attrs["schema_version"]) == 3
        assert set(h5) == {"rows", "weights"}
    _, hit_rows, _, hit = _load_through_cache(builder, frame, path, identity, "b" * 40)
    assert hit["target_frame_checkpoint"]["status"] == "hit"
    _assert_same_rows(hit_rows, rows)


def test_target_cache_file_for_other_inputs_is_recomputed_and_replaced(
    monkeypatch, tmp_path
) -> None:
    builder = _load_builder_module()
    frame = _nested_frame()
    ledger = _install_fake_engine(builder, monkeypatch, reform_specs=_REFORMS)
    path = tmp_path / "target_frame_checkpoint.h5"
    _load_through_cache(builder, frame, path, _cache_identity(builder), "a" * 40)
    engines_after_first = len(ledger.constructions)

    _, _, _, compilation = _load_through_cache(
        builder, frame, path, _cache_identity(builder, "other inputs"), "b" * 40
    )

    checkpoint = compilation["target_frame_checkpoint"]
    assert checkpoint["status"] == "miss_written"
    assert checkpoint["replaced_file_schema_version"] == 3
    assert len(ledger.constructions) > engines_after_first


def _reverse_household_ids(h5) -> None:
    household_ids = h5["rows"]["household_ids"]
    household_ids[...] = np.asarray(household_ids)[::-1]


def _double_weights(h5) -> None:
    values = h5["weights"]["values"]
    values[...] = 2.0 * np.asarray(values)


def _mark_weights_calibrated(h5) -> None:
    h5["weights"].attrs["kind"] = "calibrated"


def _widen_positions(h5) -> None:
    indices = np.asarray(h5["rows"]["indices"]).astype(np.int64)
    del h5["rows"]["indices"]
    h5["rows"].create_dataset("indices", data=indices)


def _drop_rows(h5) -> None:
    del h5["rows"]


def _drop_schema_version(h5) -> None:
    del h5.attrs["schema_version"]


def _change_identity_digest(h5) -> None:
    h5.attrs["identity_sha256"] = "0" * 64


def _store_household_ids_as_floats(h5) -> None:
    household_ids = np.asarray(h5["rows"]["household_ids"]).astype(np.float64)
    del h5["rows"]["household_ids"]
    h5["rows"].create_dataset("household_ids", data=household_ids)


@pytest.mark.parametrize(
    "alter, error, message",
    [
        (_reverse_household_ids, RuntimeError, "other households"),
        (_double_weights, RuntimeError, "household weights"),
        (_mark_weights_calibrated, RuntimeError, "household weights"),
        (_widen_positions, TypeError, "target rows.*int32"),
        (_drop_rows, RuntimeError, "no target rows"),
        (_drop_schema_version, RuntimeError, "records no schema_version"),
        (_change_identity_digest, RuntimeError, "identity hash mismatch"),
        (_store_household_ids_as_floats, RuntimeError, "other households"),
    ],
    ids=[
        "household IDs reordered",
        "weights changed",
        "weights of another kind",
        "positions stored as int64",
        "rows missing",
        "schema version missing",
        "identity digest changed",
        "household IDs stored as floats",
    ],
)
def test_target_cache_file_this_schema_cannot_have_written_is_refused(
    monkeypatch, tmp_path, alter, error, message
) -> None:
    """A file in this schema and for these inputs whose contents differ from
    what the build would write is refused, never recomputed: it was changed
    after it was written."""

    import h5py

    builder = _load_builder_module()
    frame = _nested_frame()
    _install_fake_engine(builder, monkeypatch, reform_specs=_REFORMS)
    identity = _cache_identity(builder)
    path = tmp_path / "target_frame_checkpoint.h5"
    _load_through_cache(builder, frame, path, identity, "a" * 40)
    with h5py.File(path, "r+") as h5:
        alter(h5)

    with pytest.raises(error, match=message):
        _load_through_cache(builder, frame, path, identity, "b" * 40)


def _with_staged_agi_amount(frame):
    """``frame`` with a staged household column named like a column target
    compilation computes (``agi_amount``) and keeps only as a row."""

    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables["household"] = tables["household"].assign(
        agi_amount=np.asarray([1.0, 0.0, 1.0, 0.0, 1.0])
    )
    return Frame(tables, frame.schema, {"household": frame.weights_for("household")})


_FILTERED_BY_A_WRITTEN_COLUMN = dataclasses.replace(
    _spec("household_input_of_agi_filers", "fixture", measure="household_input"),
    filter="agi_amount",
)


def _load_filtered_targets_through_cache(builder, frame, path, identity, commit):
    return builder._load_or_materialize_target_frame(
        frame,
        (*_TARGETS, _FILTERED_BY_A_WRITTEN_COLUMN),
        target_frame_checkpoint_path=path,
        target_frame_checkpoint_identity=identity,
        target_frame_checkpoint_build_commit=commit,
        maximum_microsim_batch_size=2,
    )


@pytest.mark.parametrize(
    "staged_frame",
    [_nested_frame, lambda: _with_staged_agi_amount(_nested_frame())],
    ids=["filter not staged", "filter staged under the same name"],
)
def test_target_compilation_refuses_a_filter_that_is_a_stored_row(
    monkeypatch, tmp_path, staged_frame
) -> None:
    """Calibration filters by the target frame's column, and the target frame
    holds only the staged columns: target compilation keeps ``agi_amount``
    only as a row. A target filtered by it is refused, whether or not the
    staged frame has a column of that name, and no cache file is written."""

    builder = _load_builder_module()
    _install_fake_engine(builder, monkeypatch, reform_specs=_REFORMS)
    path = tmp_path / "target_frame_checkpoint.h5"
    refusal = "household_input_of_agi_filers.*'agi_amount'"

    with pytest.raises(RuntimeError, match=refusal):
        _load_filtered_targets_through_cache(
            builder, staged_frame(), path, _cache_identity(builder), "a" * 40
        )
    assert not path.exists()
    with pytest.raises(RuntimeError, match=refusal):
        builder._materialize_target_frame_and_rows(
            staged_frame(),
            (*_TARGETS, _FILTERED_BY_A_WRITTEN_COLUMN),
            maximum_microsim_batch_size=2,
        )


@pytest.mark.parametrize(
    "staged_frame",
    [_nested_frame, lambda: _with_staged_agi_amount(_nested_frame())],
    ids=["filter not staged", "filter staged under the same name"],
)
def test_target_cache_hit_refuses_a_filter_that_is_a_stored_row(
    monkeypatch, tmp_path, staged_frame
) -> None:
    """A file holding the rows of these inputs cannot serve a target whose
    filter is one of its rows, whether or not the staged frame has a column
    of that name: the hit refuses it instead of filtering by another
    column's values or none."""

    builder = _load_builder_module()
    frame = staged_frame()
    _install_fake_engine(builder, monkeypatch, reform_specs=_REFORMS)
    identity = _cache_identity(builder)
    path = tmp_path / "target_frame_checkpoint.h5"
    _load_through_cache(builder, frame, path, identity, "a" * 40)

    with pytest.raises(
        RuntimeError, match="household_input_of_agi_filers.*'agi_amount'"
    ):
        _load_filtered_targets_through_cache(builder, frame, path, identity, "b" * 40)


def test_population_aggregate_scan_follows_helpers_and_cross_record_markers(
    tmp_path,
) -> None:
    (tmp_path / "variables").mkdir()
    (tmp_path / "tools").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "variables" / "allocation.py").write_text(
        "def _state_total(values, state):\n"
        "    return np.sum(values[state == 6])\n"
        "def _axis_total(values):\n"
        "    return np.sum(values, axis=1)\n"
        "class helper_share(Variable):\n"
        "    def formula(person, period):\n"
        "        return _state_total(values, state)\n"
        "class direct_share(Variable):\n"
        "    def formula(person, period):\n"
        "        return values / np.sum(values)\n"
        "class axis_local(Variable):\n"
        "    def formula(person, period):\n"
        "        return _axis_total(values)\n"
        "class tools_rank(Variable):\n"
        "    def formula(person, period):\n"
        "        return _rank(values)\n"
    )
    (tmp_path / "tools" / "rank.py").write_text(
        "def _rank(values):\n"
        "    return _ordered(values)\n"
        "def _ordered(values):\n"
        "    return np.argsort(values)\n"
    )
    (tmp_path / "tests" / "fixture.py").write_text(
        "class ignored_test_fixture(Variable):\n"
        "    def formula(person, period):\n"
        "        return values.sum()\n"
    )
    markers = {
        "method_sum": "values.sum()",
        "method_mean": "values.mean()",
        "method_max": "values.max()",
        "method_min": "values.min()",
        "method_median": "values.median()",
        "join_isin": "np.isin(values, ids)",
        "join_in1d": "np.in1d(values, ids)",
        "join_unique": "np.unique(values)",
        "join_bincount": "np.bincount(values)",
        "join_searchsorted": "np.searchsorted(values, ids)",
    }
    (tmp_path / "variables" / "markers.py").write_text(
        "\n".join(
            f"class {name}(Variable):\n"
            "    def formula(person, period):\n"
            f"        return {expression}\n"
            for name, expression in markers.items()
        )
    )
    found = _engine_population_aggregate_sources(tmp_path)
    assert set(found) == {"direct_share", "helper_share", "tools_rank", *markers}
    assert found["helper_share"] == ["_state_total()"]
    assert found["tools_rank"] == ["_rank()"]


def test_refusal_reads_a_value_held_only_on_baseline() -> None:
    """Target materialization and post-export scoring share one walker. It
    also reads a ``reform=`` engine's ``baseline`` simulation, which holds its
    own values and is not among the engine's branches."""
    builder = _load_builder_module()

    def engine(known, **extra):
        return SimpleNamespace(
            get_holder=lambda name: SimpleNamespace(
                get_known_periods=lambda: known.get(name, [])
            ),
            branches={},
            **extra,
        )

    root = engine({}, baseline=engine({"medicaid_slcsp_state_denominator": ["2024"]}))
    with pytest.raises(
        ValueError, match=r"computed medicaid_slcsp_state_denominator@2024"
    ):
        builder.refuse_batch_population_aggregates(
            root,
            batch=1,
            batches=3,
            work=builder.TARGET_MATERIALIZATION_PASS,
            remedy=builder.TARGET_POPULATION_AGGREGATE_REMEDY,
        )


# microcosm#1228: pinned inputs in household 4 (tax units 40 = persons 7 and
# 8, 41 = person 9, 42 = person 10). Spouses 7 and 8 net to a Schedule C
# loss; person 10's business is an SSTB, so all of it sits outside
# self_employment_income; tax unit 40's only rental is Form 4835 farm rent.
_NET_INCOME_LESS_LOSS_PINS = {
    ("total_self_employment_income", 7): 300.0,
    ("total_self_employment_income", 8): -500.0,
    ("total_self_employment_income", 9): 0.0,
    ("total_self_employment_income", 10): 150.0,
    ("self_employment_income", 10): 0.0,
    ("rental_income", 7): 0.0,
    ("rental_income", 8): 0.0,
    ("rental_income", 9): -100.0,
    ("rental_income", 10): 0.0,
    ("farm_rent_income", 7): 400.0,
    ("farm_rent_income", 8): 0.0,
    ("farm_rent_income", 9): 0.0,
    ("farm_rent_income", 10): 0.0,
    ("tax_unit_partnership_s_corp_income", 40): -50.0,
    ("tax_unit_partnership_s_corp_income", 41): 0.0,
    ("tax_unit_partnership_s_corp_income", 42): 75.0,
}


def test_net_income_less_loss_rows_materialize_signed_totals_and_nonzero_counts(
    monkeypatch,
) -> None:
    """End to end through the SOI slice (microcosm#1228): each signed concept
    sums its tax-unit total and counts the units with a nonzero total, after
    the persons of a unit net; business reads every Schedule C, SSTB
    included; line-26 rental leaves out farm rent, which only the Table 1.4
    leg carries. Hand-computed for household 4."""

    import test_support.microcosm_build.us_batched_target_materialization as harness
    from microcosm.build.us_runtime.fiscal_targets import SOI_VARIABLE_MAP

    real_record_value = harness._record_value

    def record_value(variable, record_id):
        pinned = _NET_INCOME_LESS_LOSS_PINS.get((variable, int(record_id)))
        return real_record_value(variable, record_id) if pinned is None else pinned

    monkeypatch.setattr(harness, "_record_value", record_value)
    for variable, entity in (
        ("total_self_employment_income", "person"),
        ("self_employment_income", "person"),
        ("tax_unit_partnership_s_corp_income", "tax_unit"),
    ):
        monkeypatch.setitem(harness._VARIABLE_ENTITIES, variable, entity)
    builder = _load_builder_module()
    _install_fake_engine(builder, monkeypatch, reform_specs=())
    concepts = (
        "business_net_income_less_loss",
        "business_net_profits",
        "business_net_losses",
        "partnership_and_s_corp_net_income_less_loss",
        "rent_and_royalty_net_income_less_loss",
        "rent_and_royalty_net_income",
    )
    # The fake engine installs a reduced map; add the real bindings of the
    # concepts under test.
    monkeypatch.setattr(
        builder,
        "SOI_VARIABLE_MAP",
        {
            **builder.SOI_VARIABLE_MAP,
            **{concept: SOI_VARIABLE_MAP[concept] for concept in concepts},
        },
    )
    specs = tuple(
        spec
        for concept in concepts
        for spec in (
            _soi(f"{concept}_amount", concept),
            _soi(f"{concept}_returns", concept, measure_mode="indicator_sum"),
        )
    )

    target_frame, target_rows, _, compilation = (
        builder._materialize_target_frame_and_rows(
            _nested_frame(), specs, maximum_microsim_batch_size=None
        )
    )
    assert compilation["dropped_target_names"] == []
    household = (
        _household_with_target_rows(target_frame, target_rows)
        .set_index("household_id")
        .loc[4]
    )

    # Business: units 40 (300 - 500 = -200), 41 (0), 42 (SSTB-only 150).
    assert household["business_net_income_less_loss_amount"] == -50.0
    assert household["business_net_income_less_loss_returns"] == 2.0
    assert household["business_net_profits_amount"] == 150.0
    assert household["business_net_profits_returns"] == 1.0
    assert household["business_net_losses_amount"] == 200.0
    assert household["business_net_losses_returns"] == 1.0
    # Partnership/S-corp: units 40 (-50), 41 (0), 42 (75).
    assert household["partnership_and_s_corp_net_income_less_loss_amount"] == 25.0
    assert household["partnership_and_s_corp_net_income_less_loss_returns"] == 2.0
    # Line 26 rental: unit 40's farm rent does not count; unit 41 is a loss.
    assert household["rent_and_royalty_net_income_less_loss_amount"] == -100.0
    assert household["rent_and_royalty_net_income_less_loss_returns"] == 1.0
    # The Table 1.4 leg includes farm rent and takes the positive part.
    assert household["rent_and_royalty_net_income_amount"] == 400.0
    assert household["rent_and_royalty_net_income_returns"] == 1.0


# ---------------------------------------------------------------------------
# Target values as float64 sparse rows (decision 1.1 · 3)
# ---------------------------------------------------------------------------


def _materialize_recording_columns(builder, monkeypatch, frame, batch_size):
    """Target compilation's result, and the columns it computed on the way."""

    _install_fake_engine(builder, monkeypatch, reform_specs=_REFORMS)
    computed = _record_computed_columns(builder, monkeypatch)
    target_frame, target_rows, registry, compilation = (
        builder._materialize_target_frame_and_rows(
            frame,
            _TARGETS,
            maximum_microsim_batch_size=batch_size,
        )
    )
    return target_frame, target_rows, registry, compilation, computed


def _float_bits(values) -> np.ndarray:
    """Float64 values as their bit patterns, so NaN compares equal to NaN."""

    return np.ascontiguousarray(values, dtype=np.float64).view(np.uint64)


@pytest.mark.parametrize("batch_size", [1, 2, 3, 0])
def test_target_compilation_adds_no_household_column(monkeypatch, batch_size) -> None:
    """The target frame holds the staged frame's tables and household weights
    unchanged: no value target compilation computes becomes a household
    column; every one is in the target rows only."""

    builder = _load_builder_module()
    frame = _nested_frame()
    target_frame, target_rows, _, _, _ = _materialize_recording_columns(
        builder, monkeypatch, frame, batch_size
    )

    assert {"income_tax", "state_income_tax", "jct_mock_credit"} <= set(
        target_rows.row_names
    )
    for entity in frame.entities:
        pd.testing.assert_frame_equal(
            target_frame.table(entity), frame.table(entity), check_exact=True
        )
    np.testing.assert_array_equal(
        target_frame.weights_for("household").values,
        frame.weights_for("household").values,
    )


@pytest.mark.parametrize("batch_size", [1, 2, 3, 0])
def test_target_rows_hold_every_computed_column_without_its_zeros(
    monkeypatch, batch_size
) -> None:
    builder = _load_builder_module()
    target_frame, target_rows, _, _, computed = _materialize_recording_columns(
        builder, monkeypatch, _nested_frame(), batch_size
    )
    household_ids = target_frame.table("household")["household_id"].to_numpy()
    columns = computed.columns(household_ids)

    # Every column target compilation computed, in write order: the helper
    # columns, each target measure the base simulation computes, then the JCT
    # column.
    names = tuple(columns)
    assert {"income_tax", "state_income_tax", "jct_mock_credit"} <= set(names)
    assert names[-1] == "jct_mock_credit"
    assert target_rows.row_names == names
    np.testing.assert_array_equal(target_rows.record_ids, household_ids)
    matrix = target_rows.matrix
    assert matrix.shape == (len(names), len(household_ids))
    assert matrix.data.dtype == np.float64
    assert matrix.indices.dtype == np.int32
    assert matrix.indptr.dtype == np.int32
    for position, name in enumerate(names):
        column = columns[name]
        start, stop = matrix.indptr[position], matrix.indptr[position + 1]
        nonzero = np.flatnonzero(column)
        np.testing.assert_array_equal(matrix.indices[start:stop], nonzero, name)
        np.testing.assert_array_equal(
            _float_bits(matrix.data[start:stop]), _float_bits(column[nonzero]), name
        )


@pytest.mark.parametrize("batch_size", [1, 2, 3, 0])
def test_target_rows_give_the_kernels_constraint_matrix(
    monkeypatch, batch_size
) -> None:
    """The rows of the compiled targets, looked up by measure, are the CSR the
    calibration kernel compiles from the computed columns: the same values,
    column indices and row offsets, bit for bit."""

    from microcosm.calibrate.matrix import build_constraint_matrix
    from microcosm.calibrate.target_rows import constraint_matrix_for_targets

    builder = _load_builder_module()
    target_frame, target_rows, registry, _, computed = _materialize_recording_columns(
        builder, monkeypatch, _nested_frame(), batch_size
    )
    kernel = build_constraint_matrix(
        computed.column_target_frame(target_frame), registry.to_target_set()
    )
    assert kernel.skipped == ()
    # One target reads an input household column, which no row holds.
    assert "household_input" in {spec.measure for spec in registry.specs}
    assert "household_input" not in target_rows

    stored = constraint_matrix_for_targets(
        target_rows, registry.specs, household=target_frame.table("household")
    )

    assert stored.shape == kernel.matrix.shape
    np.testing.assert_array_equal(stored.indptr, kernel.matrix.indptr)
    np.testing.assert_array_equal(stored.indices, kernel.matrix.indices)
    assert stored.data.tobytes() == kernel.matrix.data.tobytes()


@pytest.mark.parametrize("batch_size", [1, 3, 0])
def test_target_rows_keep_nan_and_infinite_values_the_kernel_skips(
    monkeypatch, batch_size
) -> None:
    """A NaN or infinite household value is stored in its row as the computed
    column holds it, and a -0.0 is left out as a zero is;
    ``build_constraint_matrix`` skips the targets whose computed columns hold a
    NaN or infinite value."""

    from microcosm.calibrate.matrix import build_constraint_matrix

    builder = _load_builder_module()
    frame = _nested_frame()
    _install_fake_engine(builder, monkeypatch, reform_specs=_REFORMS)
    monkeypatch.setattr(
        builder,
        "_base_simulation_household_columns",
        _with_non_finite_values(builder._base_simulation_household_columns),
    )
    computed = _record_computed_columns(builder, monkeypatch)
    target_frame, target_rows, registry, _ = builder._materialize_target_frame_and_rows(
        frame, _TARGETS, maximum_microsim_batch_size=batch_size
    )
    household_ids = target_frame.table("household")["household_id"].to_numpy()
    columns = computed.columns(household_ids)
    position_of = {
        int(household_id): position
        for position, household_id in enumerate(household_ids)
    }

    for name, household_id, value in _NON_FINITE_VALUES:
        position = position_of[household_id]
        # The computed column holds the value as the engine returned it.
        assert _float_bits(columns[name][position]) == _float_bits(value)
        indices, values = target_rows.row(name)
        if value == 0.0:
            assert position not in indices, name
        else:
            assert position in indices, name
            stored = values[list(indices).index(position)]
            assert _float_bits(stored) == _float_bits(value), name

    skipped = {
        skipped_target.target.name
        for skipped_target in build_constraint_matrix(
            computed.column_target_frame(target_frame), registry.to_target_set()
        ).skipped
    }
    assert skipped == {"agi_amount", "ny_snap", "ctc_amount"}


@pytest.mark.parametrize("batch_size", [1, 0])
def test_rows_from_the_computed_columns_equal_the_rows_built_while_materializing(
    monkeypatch, batch_size
) -> None:
    """The computed columns, laid side by side, give the same rows as target
    compilation built batch by batch."""

    from microcosm.calibrate.target_rows import (
        target_rows_from_household_columns,
    )

    builder = _load_builder_module()
    target_frame, target_rows, _, _, computed = _materialize_recording_columns(
        builder, monkeypatch, _nested_frame(), batch_size
    )

    from_columns = target_rows_from_household_columns(
        computed.column_target_frame(target_frame).table("household"),
        target_rows.row_names,
    )

    assert "jct_mock_credit" in target_rows.row_names
    assert from_columns.row_names == target_rows.row_names
    np.testing.assert_array_equal(from_columns.record_ids, target_rows.record_ids)
    assert from_columns.matrix.indptr.tobytes() == target_rows.matrix.indptr.tobytes()
    assert from_columns.matrix.indices.tobytes() == target_rows.matrix.indices.tobytes()
    assert from_columns.matrix.data.tobytes() == target_rows.matrix.data.tobytes()
