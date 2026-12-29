"""JCT reform branches against policyengine-us.

Target compilation scores each JCT tax-expenditure reform in a temporary branch
of each household batch's current-law simulation, with the reform's variable
set to zero by ``set_input``. These tests count the tax-benefit systems built
and cloned during the branches, and exercise the refusals: a branch that
calculated a formula reading the ``baseline`` simulation, which no simulation
here has, and a branch for a variable the batch simulation has not calculated.
The comparison of each reform's branches with simulations given the reform
that replaces the variable's formula with zero, as ``reform=`` as well as
through their system (given both, policyengine-us 2.2.1 clones the supplied
system on every construction and adds a ``baseline`` branch to the
simulation), runs once per reform in ``test_us_jct_reform_batches_part_1.py``
to ``_part_3.py``.
"""

from __future__ import annotations

import re
from itertools import chain
from pathlib import Path

import numpy as np
import pytest

from test_support.microcosm_build.us_batched_target_materialization import (
    _load_builder_module,
    _medicaid_frame,
)
from test_support.microcosm_build.us_jct_reform_batches import (
    _BATCH_SIZE,
    _BATCHES,
    JCT_REFORM_PARTS,
    JCT_TARGET_SPECS,
    _count_parameter_tree_copies,
    _count_system_builds,
    _count_system_clones,
    _income_tax_given_reform_argument,
    _jct_frame,
)


def test_the_part_files_compare_each_jct_reform_once() -> None:
    """The part files hold one case of
    ``test_jct_reform_batches_match_the_reform_argument_construction`` for each
    shipped JCT reform: ``JCT_REFORM_PARTS`` holds each reform's position once,
    and each part has the file that reads it."""

    builder = _load_builder_module()
    assert len(builder.US_JCT_TAX_EXPENDITURE_REFORMS) == 11
    assert sorted(chain.from_iterable(JCT_REFORM_PARTS)) == list(
        range(len(builder.US_JCT_TAX_EXPENDITURE_REFORMS))
    )
    part_files = sorted(
        Path(__file__).parent.glob("test_us_jct_reform_batches_part_*.py")
    )
    assert [path.name for path in part_files] == [
        f"test_us_jct_reform_batches_part_{part}.py"
        for part in range(1, len(JCT_REFORM_PARTS) + 1)
    ]
    for part, path in enumerate(part_files, 1):
        assert re.findall(
            r"^PART = (\d+)$", path.read_text(encoding="utf-8"), re.MULTILINE
        ) == [str(part)], path.name


def test_jct_reform_batches_clone_no_tax_benefit_system(monkeypatch) -> None:
    """Every shipped JCT reform, branched in each of three batches, builds and
    clones no tax-benefit system and copies no parameter tree while its
    branches run. The construction with ``reform=`` as well builds the
    reform's system once and clones it once per batch simulation, which the
    counters see."""

    builder = _load_builder_module()
    from policyengine_us import CountryTaxBenefitSystem, Microsimulation

    frame = _jct_frame()
    system = CountryTaxBenefitSystem()
    reforms = tuple(builder.US_JCT_TAX_EXPENDITURE_REFORMS)
    batches = tuple(
        builder.household_position_batches(frame.n("household"), _BATCH_SIZE)
    )
    assert len(batches) == _BATCHES
    builds = _count_system_builds(monkeypatch)
    clones = _count_system_clones(monkeypatch)
    tree_copies = _count_parameter_tree_copies(monkeypatch)
    during_branches = []
    real_branch_income_tax = builder._jct_branch_income_tax

    def counted_branch_income_tax(*args, **kwargs):
        before = (builds[0], clones[0], tree_copies[0])
        income_tax = real_branch_income_tax(*args, **kwargs)
        after = (builds[0], clones[0], tree_copies[0])
        during_branches.append(
            tuple(later - earlier for later, earlier in zip(after, before, strict=True))
        )
        return income_tax

    monkeypatch.setattr(builder, "_jct_branch_income_tax", counted_branch_income_tax)
    for batch, positions in enumerate(batches, start=1):
        _, reform_income_tax = builder._batch_target_columns(
            builder.select_households_by_position(frame, positions),
            JCT_TARGET_SPECS,
            system=system,
            microsimulation_cls=Microsimulation,
            batch=batch,
            batches=len(batches),
            refuse_population_aggregates=True,
            reforms=reforms,
        )
        assert list(reform_income_tax) == [reform.measure for reform in reforms]
    assert during_branches == [(0, 0, 0)] * (len(reforms) * _BATCHES)

    builds_before, clones_before = builds[0], clones[0]
    _income_tax_given_reform_argument(
        builder, frame, reforms[0], system, batch_size=_BATCH_SIZE
    )
    assert builds[0] > builds_before
    assert clones[0] - clones_before == _BATCHES


def _calculate_array_reaching_medicaid(builder, monkeypatch, *, in_branches_only):
    """Make household ``income_tax`` reach ``medicaid_slcsp_relative_cost_index``
    (policyengine-us 2.180.7) through ``medicaid_cost``: in branches alone, or
    in every simulation. ``income_tax`` reaches none of the formulas that read
    the ``baseline`` simulation on the installed engine."""

    real_calculate_array = builder._calculate_array

    def calculate_array_reaching_medicaid(simulation, variable, **kwargs):
        in_branch = getattr(simulation, "parent_branch", None) is not None
        if variable == "income_tax" and (in_branch or not in_branches_only):
            real_calculate_array(simulation, "medicaid_cost")
        return real_calculate_array(simulation, variable, **kwargs)

    monkeypatch.setattr(builder, "_calculate_array", calculate_array_reaching_medicaid)


def test_jct_reform_batch_refuses_a_baseline_branch_reader_on_policyengine_us(
    monkeypatch,
) -> None:
    """A JCT reform branch that calculated a formula reading the ``baseline``
    simulation is refused, in one batch, where the population-aggregate
    refusal is off: given ``reform=``, ``medicaid_slcsp_relative_cost_index``
    would be read from the ``baseline`` simulation."""

    from policyengine_us import CountryTaxBenefitSystem, Microsimulation

    builder = _load_builder_module()
    _calculate_array_reaching_medicaid(builder, monkeypatch, in_branches_only=True)
    frame = _medicaid_frame()
    reform_spec = builder.US_JCT_TAX_EXPENDITURE_REFORMS[0]
    with pytest.raises(
        ValueError,
        match=(
            rf"JCT reform {re.escape(reform_spec.measure)}: the branch of household "
            rf"batch 1/1 computed medicaid_slcsp_relative_cost_index@{builder.PERIOD}\."
        ),
    ):
        builder._batch_target_columns(
            frame,
            (),
            system=CountryTaxBenefitSystem(),
            microsimulation_cls=Microsimulation,
            batch=1,
            batches=1,
            refuse_population_aggregates=False,
            reforms=(reform_spec,),
        )


def test_a_reader_the_batch_simulation_held_is_not_refused_in_a_branch(
    monkeypatch,
) -> None:
    """A formula reading the ``baseline`` simulation that the batch
    simulation calculated before the branch, and that the branch keeps, is
    not refused: the branch's value is the batch simulation's, which no JCT
    reform changes."""

    from policyengine_us import CountryTaxBenefitSystem, Microsimulation

    builder = _load_builder_module()
    _calculate_array_reaching_medicaid(builder, monkeypatch, in_branches_only=False)
    frame = _medicaid_frame()
    reform_spec = builder.US_JCT_TAX_EXPENDITURE_REFORMS[0]
    base_columns, reform_income_tax = builder._batch_target_columns(
        frame,
        (),
        system=CountryTaxBenefitSystem(),
        microsimulation_cls=Microsimulation,
        batch=1,
        batches=1,
        refuse_population_aggregates=False,
        reforms=(reform_spec,),
    )
    assert list(reform_income_tax) == [reform_spec.measure]
    values = reform_income_tax[reform_spec.measure]
    assert values.shape == base_columns["income_tax"].shape == (frame.n("household"),)
    assert values.dtype == np.float64


def test_a_branch_is_refused_for_a_variable_the_batch_simulation_has_not_calculated(
    monkeypatch,
) -> None:
    """A JCT reform whose variable the batch simulation has not calculated is
    refused before any branch, by measure, variable and batch: a value set on
    a branch counts as supplied in policyengine-us 2.180.7's IRA formulas, so
    such a branch can score the reform differently from a new simulation.
    Here the base pass calculates nothing."""

    from policyengine_us import CountryTaxBenefitSystem, Microsimulation

    builder = _load_builder_module()
    monkeypatch.setattr(
        builder,
        "_base_simulation_household_columns",
        lambda frame, target_specs, **kwargs: {
            "income_tax": np.zeros(frame.n("household"), dtype=np.float64)
        },
    )
    branches = []
    monkeypatch.setattr(
        builder,
        "_jct_branch_income_tax",
        lambda *args, **kwargs: branches.append(kwargs["reform_spec"]),
    )
    (reform_spec,) = [
        reform
        for reform in builder.US_JCT_TAX_EXPENDITURE_REFORMS
        if reform.neutralized_variable == "traditional_ira_contributions"
    ]
    frame = _jct_frame()
    with pytest.raises(
        ValueError,
        match=(
            rf"JCT reform {re.escape(reform_spec.measure)}: the simulation of "
            r"household batch 1/1 has not calculated traditional_ira_contributions "
            rf"at {builder.PERIOD}"
        ),
    ):
        builder._batch_target_columns(
            frame,
            (),
            system=CountryTaxBenefitSystem(),
            microsimulation_cls=Microsimulation,
            batch=1,
            batches=1,
            refuse_population_aggregates=False,
            reforms=(reform_spec,),
        )
    assert branches == []
