"""JCT reform batches against policyengine-us.

Target compilation scores each JCT tax-expenditure reform in household batches,
each batch engine given the reform's tax-benefit system. These tests count
system clones and exercise the two refusals that stand in for the missing
``baseline`` branch. The comparison of each reform with the construction it
replaced, which passed ``reform=`` as well (given both, policyengine-us 2.2.1
clones the supplied system on every construction and adds a ``baseline``
branch to the engine), runs once per reform in
``test_us_jct_reform_batches_part_1.py`` to ``_part_3.py``.
"""

from __future__ import annotations

import re
from itertools import chain
from pathlib import Path

import pytest

from test_support.microcosm_build.us_batched_target_materialization import (
    _load_builder_module,
    _medicaid_frame,
)
from test_support.microcosm_build.us_jct_reform_batches import (
    _BATCH_SIZE,
    _BATCHES,
    JCT_REFORM_PARTS,
    _count_parameter_tree_copies,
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
    """One JCT reform in three batches clones no tax-benefit system and copies
    no parameter tree. The construction with ``reform=`` as well cloned the
    reform's system once per batch engine, which the counter sees."""

    builder = _load_builder_module()
    from policyengine_us import CountryTaxBenefitSystem, Microsimulation

    frame = _jct_frame()
    system = CountryTaxBenefitSystem()
    reform_spec = builder.US_JCT_TAX_EXPENDITURE_REFORMS[0]
    assert (
        len(
            tuple(builder.household_position_batches(frame.n("household"), _BATCH_SIZE))
        )
        == _BATCHES
    )
    clones = _count_system_clones(monkeypatch)
    tree_copies = _count_parameter_tree_copies(monkeypatch)

    builder._reform_household_income_tax(
        base_frame=frame,
        reform_spec=reform_spec,
        system=system,
        microsimulation_cls=Microsimulation,
        n_households=frame.n("household"),
        batch_size=_BATCH_SIZE,
    )
    assert clones[0] == 0
    assert tree_copies[0] == 0

    _income_tax_given_reform_argument(
        builder, frame, reform_spec, system, batch_size=_BATCH_SIZE
    )
    assert clones[0] == _BATCHES


def test_jct_reform_refuses_moved_behavioral_responses_on_policyengine_us(
    monkeypatch,
) -> None:
    """A reform whose system moves a labor-supply elasticity is refused by
    name, as read from the real reform system's parameters, before any batch
    engine is built."""

    from policyengine_core.reforms import Reform
    from policyengine_us import CountryTaxBenefitSystem, Microsimulation

    builder = _load_builder_module()
    income_elasticity = "gov.simulation.labor_supply_responses.elasticities.income"
    monkeypatch.setattr(
        builder,
        "_make_zero_variable_reform",
        lambda system, variable_name: Reform.from_dict(
            {income_elasticity: {f"{builder.PERIOD}-01-01": -0.05}},
            country_id="us",
        ),
    )
    constructions = [0]

    class CountingMicrosimulation(Microsimulation):
        def __init__(self, *args, **kwargs):
            constructions[0] += 1
            super().__init__(*args, **kwargs)

    frame = _jct_frame()
    reform_spec = builder.US_JCT_TAX_EXPENDITURE_REFORMS[0]
    with pytest.raises(
        ValueError,
        match=(
            rf"{re.escape(reform_spec.measure)}.* off baseline at {builder.PERIOD}: "
            r"gov\.simulation\.labor_supply_responses\.elasticities\.income\."
        ),
    ):
        builder._reform_household_income_tax(
            base_frame=frame,
            reform_spec=reform_spec,
            system=CountryTaxBenefitSystem(),
            microsimulation_cls=CountingMicrosimulation,
            n_households=frame.n("household"),
            batch_size=_BATCH_SIZE,
        )
    assert constructions[0] == 0


def test_jct_reform_batch_refuses_a_baseline_branch_reader_on_policyengine_us(
    monkeypatch,
) -> None:
    """A JCT batch engine that computed a formula reading the ``baseline``
    branch is refused, in one batch, where the population-aggregate refusal is
    off. ``income_tax`` reaches none of those formulas on the installed engine,
    so the engine here also computes ``medicaid_cost``, which reaches
    ``medicaid_slcsp_relative_cost_index`` (from policyengine-us 2.180.7): given
    ``reform=``, that index would be read from the ``baseline`` branch."""

    from policyengine_us import CountryTaxBenefitSystem, Microsimulation

    builder = _load_builder_module()
    real_calculate_array = builder._calculate_array

    def calculate_array_reaching_medicaid(simulation, variable, **kwargs):
        if variable == "income_tax":
            real_calculate_array(simulation, "medicaid_cost")
        return real_calculate_array(simulation, variable, **kwargs)

    monkeypatch.setattr(builder, "_calculate_array", calculate_array_reaching_medicaid)
    frame = _medicaid_frame()
    reform_spec = builder.US_JCT_TAX_EXPENDITURE_REFORMS[0]
    with pytest.raises(
        ValueError,
        match=(
            rf"{re.escape(reform_spec.measure)}.*household batch 1/1 computed "
            rf"medicaid_slcsp_relative_cost_index@{builder.PERIOD}\."
        ),
    ):
        builder._reform_household_income_tax(
            base_frame=frame,
            reform_spec=reform_spec,
            system=CountryTaxBenefitSystem(),
            microsimulation_cls=Microsimulation,
            n_households=frame.n("household"),
            batch_size=None,
        )
