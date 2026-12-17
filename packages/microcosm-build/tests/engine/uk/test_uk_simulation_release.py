"""A UK measure resolver releases every policyengine-uk simulation it built.

policyengine-uk simulations refer to themselves in cycles, so deleting one
frees nothing until a garbage collection runs. ``UKMeasureResolver.release``
empties the holders of its simulation, of each counterfactual and of the
annual-income simulation, so their arrays are freed at once, and drops the
resolver's references to them, so the pass's collection frees the rest. The
comparison with the published build and the measure step release a resolver
this way before the next one is built.
"""

from __future__ import annotations

import sys
import weakref

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.measure_simulation import UKMeasureResolver
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.frame import WeightKind

#: policyengine-us's cache of rules pinned to earlier federal law, which the
#: release clears only when it is loaded.
PINNED_RULES_MODULE = "policyengine_us.tools.pinned_tbs"


def _frame():
    """Three adults living alone, with the descriptors of each one's year:
    a full-year earner who sacrifices salary into a pension, a part-year
    earner and a pensioner."""

    ids = np.arange(3, dtype=np.int64)
    person = {
        "person_id": ids,
        "person_benunit_id": ids,
        "person_household_id": ids,
        "age": [45.0, 30.0, 75.0],
        "employment_income": [60_000.0, 24_000.0, 0.0],
        "pension_contributions_via_salary_sacrifice": [5_000.0, 0.0, 0.0],
        "private_pension_income": [0.0, 0.0, 9_000.0],
        "state_pension_reported": [0.0, 0.0, 11_500.0],
        "is_benunit_head": [True] * 3,
        "is_parent": [False] * 3,
        "employment_income_annual_share": [1.0, 0.5, 1.0],
        "employment_income_other_spells": [0.0] * 3,
        "self_employment_income_annual_share": [1.0] * 3,
        "self_employment_income_other_spells": [0.0] * 3,
        "private_pension_income_annual_share": [1.0] * 3,
        "contributory_benefits_annual_share": [1.0] * 3,
    }
    return uk_national_frame(
        person=pd.DataFrame(person),
        benunit=pd.DataFrame({"benunit_id": ids, "dependent_children": 0}),
        household=pd.DataFrame(
            {
                "household_id": ids,
                "household_weight": [1.0] * 3,
                "region": "LONDON",
                "council_tax": 0.0,
                "rent": 0.0,
                "tenure_type": "OWNED_OUTRIGHT",
                "main_residence_value": 250_000.0,
            }
        ),
        time_period="2024",
        weight_kind=WeightKind.DESIGN,
    )


def _holder_maps(simulation) -> list[dict]:
    return [population._holders for population in simulation.populations.values()]


def test_release_empties_each_simulation_and_a_collection_frees_them(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.delitem(sys.modules, PINNED_RULES_MODULE, raising=False)
    resolver = UKMeasureResolver(
        simulation_source=None,
        frame=_frame(),
        scratch_dir=tmp_path,
        year=2025,
    )
    assert callable(getattr(resolver, "release", None))
    # Build the annual-income simulation and one counterfactual, as the
    # annual measures and the salary-sacrifice measures do.
    resolver.compute("person", "employment_income_annual")
    resolver.counterfactual_delta(
        {
            "kind": "input_substitution_counterfactual",
            "zeroed_input": "pension_contributions_via_salary_sacrifice",
            "folded_into": "employment_income",
            "output_variable": "income_tax",
            "from_entity": "person",
        },
        2025,
    )
    simulations = [
        resolver.simulation,
        resolver._annual_income_simulation_cache,
        *resolver._counterfactuals.values(),
    ]
    assert len(simulations) == 3
    assert len({id(simulation) for simulation in simulations}) == 3
    holder_maps = [
        holders for simulation in simulations for holders in _holder_maps(simulation)
    ]
    # Each simulation holds the arrays it calculated.
    assert all(
        any(holders for holders in _holder_maps(simulation))
        for simulation in simulations
    )
    references = [weakref.ref(simulation) for simulation in simulations]
    del simulations

    resolver.release()

    assert all(holders == {} for holders in holder_maps)
    assert resolver.simulation is None
    assert resolver._annual_income_simulation_cache is None
    assert resolver._counterfactuals == {}
    from microcosm.frame.adapters.engine_release import collect_pass_garbage

    collect_pass_garbage()
    assert [reference() for reference in references] == [None, None, None]
    # A UK build never loads policyengine-us's cache to release it.
    assert PINNED_RULES_MODULE not in sys.modules
