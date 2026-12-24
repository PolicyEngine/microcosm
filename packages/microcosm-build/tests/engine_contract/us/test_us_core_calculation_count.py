"""What policyengine-core's count of formula runs covers on the US engine.

The household-batch check reads that count for a branch the engine emptied
before the check (``microcosm.data.us_engine_variables.engine_known_periods``).
The stand-in engines in ``engine_free/us/test_us_household_batches.py`` count
the way this test shows core counts.
"""

from __future__ import annotations

import pytest

from microcosm.build.us_runtime.household_batches import (
    checked_batch_engine,
    record_engine_branches,
)
from microcosm.data.us_engine_variables import (
    POPULATION_AGGREGATE_VARIABLES,
    engine_known_periods,
)

YEAR = 2026
AGGREGATE = "household_income_decile"
#: An ordinary formula, which the aggregate reads.
ORDINARY = "household_count_people"
#: A formula neither of them reads. The test replaces it with one that raises.
RAISING = "household_size"


def _ran_in(counts, variable: str) -> set[tuple[str, ...]]:
    """The branch paths in which core counted a run of ``variable``'s formula."""
    return {
        (*record["parent_branches"], record["branch"])
        for record in counts.to_dict()["formulas"]
        if record["variable"] == variable and record["formula_runs"] > 0
    }


def _two_households():
    """An engine with two Texas households, of one adult and of two."""
    from policyengine_us import Simulation

    people = {"one": ["first"], "two": ["second", "third"]}
    return Simulation(
        situation={
            "people": {
                member: {"age": {str(YEAR): 40}}
                for members in people.values()
                for member in members
            },
            "households": {
                household: {
                    "members": members,
                    "state_code": {str(YEAR): "TX"},
                    # Given, so the aggregate doesn't calculate every tax.
                    "household_net_income": {str(YEAR): 30_000 * len(members)},
                }
                for household, members in people.items()
            },
        }
    )


def test_core_counts_a_branch_made_before_the_count() -> None:
    from policyengine_us.tools.period_branch import released

    simulation = _two_households()
    attached = simulation.get_branch("attached")

    with record_engine_branches(simulation):
        with released(attached.temporary_branch("temporary")) as temporary:
            temporary.calculate(AGGREGATE, YEAR)

        # The engine has emptied the temporary branch. Only the count is left.
        assert temporary.populations == {}
        assert _ran_in(simulation._target_materialization_counts, AGGREGATE) == {
            ("default", "attached", "temporary")
        }
        assert engine_known_periods(simulation, POPULATION_AGGREGATE_VARIABLES) == {
            (AGGREGATE, str(YEAR))
        }


def test_core_counts_the_formulas_of_branches_the_engine_emptied(monkeypatch) -> None:
    from policyengine_us.tools.period_branch import released

    simulation = _two_households()

    def raises_after_the_aggregate(household, period):
        household(AGGREGATE, period)
        raise ZeroDivisionError

    formulas = simulation.tax_benefit_system.get_variable(RAISING).formulas
    monkeypatch.setitem(formulas, next(iter(formulas)), raises_after_the_aggregate)

    with record_engine_branches(simulation):
        counts = simulation._target_materialization_counts
        with released(simulation.temporary_branch("outer")) as outer:
            with released(outer.temporary_branch("inner")) as inner:
                inner.calculate(AGGREGATE, YEAR)
        with pytest.raises(ZeroDivisionError):
            with released(simulation.temporary_branch("failed")) as failed:
                failed.calculate(RAISING, YEAR)
        simulation.calculate(ORDINARY, YEAR)

        # The engine has emptied all three branches. Only the count is left.
        assert [branch.populations for branch in (outer, inner, failed)] == [{}] * 3
        emptied = {("default", "outer", "inner"), ("default", "failed")}
        assert _ran_in(counts, AGGREGATE) == emptied
        assert _ran_in(counts, ORDINARY) == {("default",), *emptied}
        assert _ran_in(counts, RAISING) == {("default", "failed")}
        assert engine_known_periods(simulation, POPULATION_AGGREGATE_VARIABLES) == {
            (AGGREGATE, str(YEAR))
        }

    # Core doesn't count a baseline that is none of the simulation's branches,
    # so the check refuses when that baseline's branch was emptied.
    outside = simulation.clone(clone_tax_benefit_system=False)
    simulation.baseline = outside
    with record_engine_branches(simulation):
        with released(outside.temporary_branch("temporary")) as temporary:
            temporary.calculate(AGGREGATE, YEAR)
        assert _ran_in(simulation._target_materialization_counts, AGGREGATE) == set()
        with pytest.raises(RuntimeError, match="emptied before it was checked"):
            engine_known_periods(simulation, POPULATION_AGGREGATE_VARIABLES)
    simulation.baseline = None

    # An error that ends the batch still ends the count and frees the engine.
    with pytest.raises(ZeroDivisionError):
        with checked_batch_engine(
            simulation,
            refuse_population_aggregates=True,
            batch=1,
            batches=2,
            work="The probe pass",
            remedy="so it is refused.",
        ):
            with released(simulation.temporary_branch("failed")) as failed:
                failed.calculate(RAISING, YEAR)
    assert simulation.populations == {}
    assert not vars(simulation).keys() & {
        "_calculation_counts",
        "_target_materialization_branches",
        "_target_materialization_counts",
        "get_branch",
    }
