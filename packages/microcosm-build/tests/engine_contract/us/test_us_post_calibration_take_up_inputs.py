"""Which columns written between the release tool's repeated passes reach them.

``tools/build_us_fiscal_refresh_release.py`` computes December
``uncapped_ssi`` and ``is_medicaid_eligible`` for every person on the
pre-calibration frame and again on the calibrated export frame. These tests
intersect each variable's static dependency graph in the installed engine
(``variable_dependency_closure``: every variable its formulas can read, on any
branch and in any period) with the columns the stages between the two passes
write.

On policyengine-us 2.247.2:

* December ``uncapped_ssi``'s graph reaches twelve columns that stages
  between the two SSI passes write, all through one variable: the Social
  Security COLA factors and calculated benefits read
  ``social_security_cola_means_test_withheld``, and through it adjusted gross
  income. That variable reads nothing while the COLA means test of
  ``gov.contrib.ssa.benefit_levers.cola`` is off, as it is in the release
  year. Without it the graph reaches no column written between the passes. The
  graph reads no weight and no population aggregate. The reuse's list adds
  three take-up flags (ACA, Medicaid and SNAP), which the engine reads only
  through Virginia's test of a parent's own Medicaid coverage, behind the same
  means test. The reuse's digest follows the full list, so it reruns each
  household the stages write to.
* Between the two Medicaid passes, the Medicaid and SNAP take-up stages' flags
  and three outputs of the other-health-insurance stage are inputs of
  ``is_medicaid_eligible``. ``takes_up_snap_if_eligible`` reaches it only
  through the Medicaid work-requirement formulas (in ``is_medicaid_eligible``
  and ``is_medicaid_ineligible_due_to_work_requirement``), which run only when
  a work requirement applies, and none applies in 2024.
  ``takes_up_medicaid_if_eligible`` also reaches it in 2024 via the 42 CFR
  435.119(c) adult-group child-coverage requirement
  (``meets_medicaid_adult_group_child_coverage_requirement`` ->
  ``has_child_coverage_for_medicaid_adult_group`` -> ``medicaid_enrolled``);
  that rule finds a caretaker's children through the claiming tax unit and,
  since 2.239.23, through each child's parent ids, always inside one
  household. The reuse digest includes ``takes_up_medicaid_if_eligible`` so
  households with modified flags are safely rerun. Since 2.242.5 a child's
  Basic Health Program enrollment also counts as coverage under that rule, so
  ``takes_up_basic_health_program_if_eligible`` is an input too; no stage
  between the passes writes it. The other-health outputs also reach it
  through formulas that run in 2024.

``engine_workflow/us/test_us_post_calibration_take_up_inputs.py`` runs the
release tool's passes on a small frame to confirm both results.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

import pytest

from microcosm.build.us_runtime.household_pass_inputs import us_household_pass_inputs
from microcosm.frame.adapters.policyengine_us import (
    PolicyEngineUSVariableMetadataIndex,
    VariableDependencyClosure,
)
from test_support.microcosm_build.us_batched_target_materialization import (
    _load_builder_module,
)
from test_support.microcosm_build.us_post_calibration_take_up_inputs import (
    MEDICAID_PASS_VARIABLE,
    SSI_PASS_VARIABLE,
    StageOutputs,
    main_frame_assignments,
    stages_between_medicaid_passes,
    stages_between_ssi_passes,
)

#: The variables ``is_medicaid_eligible`` and
#: ``is_medicaid_ineligible_due_to_work_requirement`` read only inside
#: inactive-in-2024 work-requirement gate blocks.
_WORK_REQUIREMENT_READS = (
    "ar_medicaid_work_requirement_eligible",
    "is_medicaid_work_requirement_applicable_adult",
    "medicaid_work_requirement_eligible",
)
_WORK_REQUIREMENT_GATE_CONSUMERS = (
    MEDICAID_PASS_VARIABLE,
    "is_medicaid_ineligible_due_to_work_requirement",
)
#: 42 CFR 435.119(c) adult-group child-coverage edge introduced in
#: policyengine-us 2.180.7, through which a child's Medicaid take-up reaches
#: a caretaker's adult-group Medicaid eligibility in 2024.
_CHILD_COVERAGE_EDGE = (
    "meets_medicaid_adult_group_child_coverage_requirement",
    "has_child_coverage_for_medicaid_adult_group",
)
#: Formulas the population-aggregate scan in
#: ``test_us_batched_target_materialization.py`` marks and its review accepts
#: as joins within one household: each person's claiming tax unit is in the
#: person's own household. A selection of whole households keeps them.
_HOUSEHOLD_CLAIMING_JOINS = (
    "medicaid_has_known_claiming_tax_unit",
    "medicaid_household_income",
    "medicaid_household_size",
)


@pytest.fixture(scope="module")
def builder():
    return _load_builder_module()


@pytest.fixture(scope="module")
def metadata_index() -> PolicyEngineUSVariableMetadataIndex:
    return PolicyEngineUSVariableMetadataIndex()


def _closure_identity(closure: VariableDependencyClosure) -> tuple:
    return (
        closure.engine_version,
        len(closure.input_leaves),
        len(closure.formula_nodes),
        len(closure.edges),
        closure.sha256,
    )


def _graph_nodes_written(
    closure: VariableDependencyClosure, stages: tuple[StageOutputs, ...]
) -> dict[str, tuple[str, ...]]:
    nodes = set(closure.input_leaves) | set(closure.formula_nodes)
    return {stage.name: tuple(sorted(set(stage.columns) & nodes)) for stage in stages}


def _listed_columns_written(
    variable: str,
    stages: tuple[StageOutputs, ...],
    metadata_index: PolicyEngineUSVariableMetadataIndex,
) -> dict[str, tuple[str, ...]]:
    """The same intersection with the reuse's full input list, which adds the
    reads the static graph does not follow."""

    from policyengine_us.system import system

    listed = {
        column.name
        for column in us_household_pass_inputs(
            variable, metadata_index=metadata_index, system=system
        ).columns
    }
    return {stage.name: tuple(sorted(set(stage.columns) & listed)) for stage in stages}


def _reachable(
    closure: VariableDependencyClosure,
    *,
    without_edges: set[tuple[str, str]],
) -> set[str]:
    dependencies: dict[str, set[str]] = defaultdict(set)
    for consumer, dependency in closure.edges:
        if (consumer, dependency) not in without_edges:
            dependencies[consumer].add(dependency)
    reached: set[str] = set()
    pending = [closure.root]
    while pending:
        variable = pending.pop()
        if variable in reached:
            continue
        reached.add(variable)
        pending.extend(dependencies[variable] - reached)
    return reached


def _applies_block_lines(source_path: Path) -> list[range]:
    """Line ranges of inactive-in-2024 work-requirement guard bodies in one
    source file (``if <param>.applies:``, ``if work_requirement_in_effect.any():``,
    or ``if has_federal_work_requirement:``)."""

    tree = ast.parse(source_path.read_text())
    ranges = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and (
            (isinstance(node.test, ast.Attribute) and node.test.attr == "applies")
            or (
                isinstance(node.test, ast.Name)
                and node.test.id == "has_federal_work_requirement"
            )
            or (
                isinstance(node.test, ast.Call)
                and isinstance(node.test.func, ast.Attribute)
                and node.test.func.attr == "any"
                and isinstance(node.test.func.value, ast.Name)
                and node.test.func.value.id == "work_requirement_in_effect"
            )
        ):
            ranges.append(range(node.body[0].lineno, node.body[-1].end_lineno + 1))
    return ranges


def test_release_tool_runs_these_stages_between_the_ssi_passes(builder) -> None:
    """The stage list the other tests use is the one ``_main`` runs.

    Every ``base_frame = f(...)`` between the first December SSI pass and the
    second names its stage, in build order, and the export frame is the
    calibrated-weight copy of ``base_frame``. A new stage between the passes
    fails here until its columns are checked.
    """

    assignments = main_frame_assignments(builder)
    between = [
        called
        for line, called in assignments.base_frame_calls
        if assignments.first_ssi_pass_line < line < assignments.second_ssi_pass_line
    ]

    assert between == [
        stage.builder_call for stage in stages_between_ssi_passes(builder)
    ]
    assert assignments.ssi_pass_frames == ("base_frame", "export_frame")
    export_calls = [
        (line, called)
        for line, called in assignments.export_frame_calls
        if line < assignments.second_ssi_pass_line
    ]
    assert sorted(called for _, called in export_calls) == [
        "_with_calibrated_weights",
        "_with_l0_refit_weights",
    ]
    last_stage_line = max(
        line
        for line, _ in assignments.base_frame_calls
        if line < assignments.second_ssi_pass_line
    )
    assert all(line > last_stage_line for line, _ in export_calls)
    assert [stage.builder_call for stage in stages_between_medicaid_passes()] == (
        between[between.index("_with_medicaid_take_up_outputs") :]
    )


def test_stage_columns_reach_december_uncapped_ssi_only_through_the_cola_means_test(
    builder, metadata_index
) -> None:
    """Each column written between the two SSI passes that December
    ``uncapped_ssi``'s graph reaches, it reaches through
    ``social_security_cola_means_test_withheld``, which reads nothing while
    the COLA means test is off, as it is in the release year and the year
    before."""

    from policyengine_us import CountryTaxBenefitSystem

    closure = metadata_index.variable_dependency_closure(SSI_PASS_VARIABLE)
    # A new engine graph needs this review again.
    assert _closure_identity(closure) == (
        "2.247.2",
        983,
        2888,
        11456,
        "c69b227b46ac935579307048649d5b92395fa779ca4126e5cafe671f5afd5c26",
    )

    expected = {
        "ssi_take_up": ("takes_up_ssi_if_eligible",),
        "scf_auto_loans": ("qualified_passenger_vehicle_loan_interest",),
        "scf_education_debt": (),
        "sipp_vehicles": ("household_vehicles_owned", "household_vehicles_value"),
        "voluntary_filing": ("would_file_taxes_voluntarily",),
        # The tip deduction's occupation test reads the occupation code. The
        # static graph follows that read since 2.239.23.
        "sipp_tips": ("tip_income", "treasury_tipped_occupation_code"),
        "org_wages": ("fsla_overtime_premium", "is_military"),
        "aca_marketplace": (),
        "medicaid_take_up": (),
        "snap_state_take_up": (),
        "other_health_insurance": (
            "health_insurance_premiums",
            "health_insurance_premiums_without_medicare_part_b",
            "is_self_employed",
        ),
    }
    stages = stages_between_ssi_passes(builder)
    assert _graph_nodes_written(closure, stages) == expected
    # The list also follows the engine's helpers. From 2.239.23 the one that
    # finds the parents whose income is deemed to a child, called by
    # ``medicaid_parental_medical_expense_share``, asks in Virginia whether
    # each parent qualifies for Medicaid (``va_medicaid_parent_eligible``),
    # and that calculation reads the three take-up flags.
    assert _listed_columns_written(SSI_PASS_VARIABLE, stages, metadata_index) == (
        expected
        | {
            "aca_marketplace": ("takes_up_aca_if_eligible",),
            "medicaid_take_up": ("takes_up_medicaid_if_eligible",),
            "snap_state_take_up": ("takes_up_snap_if_eligible",),
        }
    )

    means_test = "social_security_cola_means_test_withheld"
    reached = _reachable(
        closure,
        without_edges={edge for edge in closure.edges if edge[1] == means_test},
    )
    assert "adjusted_gross_income" not in reached
    assert all(not set(stage.columns) & reached for stage in stages)
    # So does the formula whose helper reads the take-up flags.
    assert "medicaid_parental_medical_expense_share" in closure.formula_nodes
    assert "medicaid_parental_medical_expense_share" not in reached
    parameters = CountryTaxBenefitSystem().parameters
    for year in (builder.PERIOD - 1, builder.PERIOD):
        cola = parameters(f"{year}-01-01").gov.contrib.ssa.benefit_levers.cola
        assert not cola.means_test.enabled, year


def test_take_up_and_other_health_outputs_are_medicaid_eligibility_inputs(
    metadata_index,
) -> None:
    closure = metadata_index.variable_dependency_closure(MEDICAID_PASS_VARIABLE)
    assert _closure_identity(closure) == (
        "2.247.2",
        1117,
        3627,
        14413,
        "4106133245269d2c71d72bdebdb00250b92b49b5917e0eff298e896601938a3c",
    )

    expected = {
        "medicaid_take_up": ("takes_up_medicaid_if_eligible",),
        "snap_state_take_up": ("takes_up_snap_if_eligible",),
        "other_health_insurance": (
            "health_insurance_premiums",
            "health_insurance_premiums_without_medicare_part_b",
            "is_self_employed",
        ),
    }
    stages = stages_between_medicaid_passes()
    assert _graph_nodes_written(closure, stages) == expected
    assert (
        _listed_columns_written(MEDICAID_PASS_VARIABLE, stages, metadata_index)
        == expected
    )
    # The adult group's child-coverage rule reads Basic Health Program
    # enrollment, and with it this flag. No stage above writes it.
    assert "takes_up_basic_health_program_if_eligible" in closure.input_leaves


def test_take_up_reaches_medicaid_eligibility_only_through_work_requirements(
    builder, metadata_index
) -> None:
    """In 2024, SNAP take-up cannot change Medicaid eligibility, while Medicaid
    take-up reaches adult-group eligibility only through the 42 CFR 435.119(c)
    child-coverage requirement (and work requirements, which are off in 2024).

    Both ``is_medicaid_eligible`` and
    ``is_medicaid_ineligible_due_to_work_requirement`` read the three
    work-requirement variables only inside guard blocks that are false in 2024.
    Without those gated reads, the graph no longer reaches
    ``takes_up_snap_if_eligible``, and without the single 42 CFR 435.119(c)
    child-coverage edge it no longer reaches ``takes_up_medicaid_if_eligible``
    either, while still reaching every other-health output.
    """

    import policyengine_us
    from policyengine_us import CountryTaxBenefitSystem

    # Receipt paths are relative to the installed package directory.
    package_root = Path(policyengine_us.__file__).parent
    closure = metadata_index.variable_dependency_closure(MEDICAID_PASS_VARIABLE)
    for consumer in _WORK_REQUIREMENT_GATE_CONSUMERS:
        for variable in _WORK_REQUIREMENT_READS:
            receipts = [
                receipt
                for receipt in metadata_index.consumer_receipts(variable)
                if receipt.consumer == consumer
            ]
            assert receipts, (consumer, variable)
            for receipt in receipts:
                applies_blocks = _applies_block_lines(package_root / receipt.path)
                assert any(receipt.line in block for block in applies_blocks), receipt

    parameters = CountryTaxBenefitSystem().parameters(f"{builder.PERIOD}-01-01")
    federal_wr = parameters.gov.hhs.medicaid.eligibility.work_requirements
    assert federal_wr.applies is False
    assert all(
        int(month) == 0
        for month in federal_wr.early_enforcement_start_month.application._children.values()
    )
    assert all(
        int(month) == 0
        for month in federal_wr.early_enforcement_start_month.renewal._children.values()
    )
    assert parameters.gov.states.ar.dhs.medicaid.work_requirements.applies is False

    work_req_edges = {
        (consumer, variable)
        for consumer in _WORK_REQUIREMENT_GATE_CONSUMERS
        for variable in _WORK_REQUIREMENT_READS
    }
    reached_without_work_reqs = _reachable(
        closure,
        without_edges=work_req_edges,
    )
    assert "takes_up_snap_if_eligible" not in reached_without_work_reqs
    assert "takes_up_medicaid_if_eligible" in reached_without_work_reqs

    reached_without_child_coverage = _reachable(
        closure,
        without_edges=work_req_edges | {_CHILD_COVERAGE_EDGE},
    )
    assert "takes_up_medicaid_if_eligible" not in reached_without_child_coverage
    assert "takes_up_snap_if_eligible" not in reached_without_child_coverage
    assert {
        "health_insurance_premiums",
        "health_insurance_premiums_without_medicare_part_b",
        "is_self_employed",
    } <= reached_without_child_coverage


def test_neither_pass_variable_reads_weights_or_population_aggregates(
    builder, metadata_index
) -> None:
    """New weights leave both values unchanged, and so does dropping other
    households: no formula in either graph reads a weight or aggregates over
    the simulation's population."""

    for variable, household_joins in (
        (SSI_PASS_VARIABLE, set()),
        (MEDICAID_PASS_VARIABLE, set(_HOUSEHOLD_CLAIMING_JOINS)),
    ):
        closure = metadata_index.variable_dependency_closure(variable)
        nodes = set(closure.input_leaves) | set(closure.formula_nodes)
        assert not nodes & set(builder.US_POPULATION_AGGREGATE_VARIABLES), variable
        assert not {node for node in nodes if node.endswith("_weight")}, variable
        assert nodes & set(_HOUSEHOLD_CLAIMING_JOINS) == household_joins, variable
