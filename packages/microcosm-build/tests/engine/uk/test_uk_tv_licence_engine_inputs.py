"""The levelled LCFS licence flag writes the engine's TV licence inputs (microcosm#2040).

policyengine-uk reads ``household_owns_tv`` through ``tv_licence_required``,
whose default it is, and ``would_evade_tv_licence_fee``, both household
booleans; the release keeps both. The stage finds the free licences from
``tv_licence_free_licence_share``, a household float the engine computes.
"""

from __future__ import annotations

from microcosm.build.uk_runtime.lcfs_consumption import (
    UK_LCFS_CONSUMPTION_ENGINE_PREDICTORS,
    UK_TV_LICENCE_FREE_SHARE_VARIABLE,
    UK_TV_LICENCE_INPUT_COLUMNS,
)
from microcosm.build.uk_runtime.national_frame import (
    UK_RELEASE_EXPORT_DROPPED_COLUMNS,
)


def test_tv_licence_inputs_are_the_engines_household_booleans() -> None:
    from policyengine_uk import CountryTaxBenefitSystem

    variables = CountryTaxBenefitSystem().variables
    for name in UK_TV_LICENCE_INPUT_COLUMNS:
        assert name not in UK_RELEASE_EXPORT_DROPPED_COLUMNS["household"]
        variable = variables[name]
        assert variable.entity.key == "household"
        assert variable.value_type is bool
    free = variables[UK_TV_LICENCE_FREE_SHARE_VARIABLE]
    assert free.entity.key == "household"
    assert free.value_type is float
    assert UK_TV_LICENCE_FREE_SHARE_VARIABLE in UK_LCFS_CONSUMPTION_ENGINE_PREDICTORS


def test_a_household_that_needs_no_licence_is_not_required_to_hold_one() -> None:
    """The stage writes ``household_owns_tv`` false for the households the BBC
    counts as needing no licence; the engine then requires none of them."""

    from policyengine_uk import Simulation

    def required(owns_tv: bool) -> bool:
        simulation = Simulation(
            situation={
                "people": {"adult": {"age": {2025: 40}}},
                "benunits": {"benunit": {"members": ["adult"]}},
                "households": {
                    "household": {
                        "members": ["adult"],
                        "household_owns_tv": {2025: owns_tv},
                    }
                },
            }
        )
        return bool(simulation.calculate("tv_licence_required", 2025)[0])

    assert required(True)
    assert not required(False)
