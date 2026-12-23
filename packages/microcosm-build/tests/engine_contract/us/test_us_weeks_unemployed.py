"""Tests split from packages/microcosm-build/tests/test_us_weeks_unemployed.py."""

# ruff: noqa: F403, F405
import json
import re
from importlib.resources import files

from test_support.microcosm_build.us_weeks_unemployed import *

_STATE_UI_INPUT = re.compile(r"[a-z]{2}_ui_")
#: The state programs that ``total_unemployment_compensation`` adds up when a
#: person reports no unemployment compensation.
_MODELED_UI_PROGRAMS = "modeled_state_unemployment_compensation"


def _names_in_code(code) -> set[str]:
    """Every string constant in a formula, inside its lists and lambdas too."""

    names: set[str] = set()
    pending = list(code.co_consts)
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            names.add(value)
        elif isinstance(value, (tuple, frozenset)):
            pending.extend(value)
        elif hasattr(value, "co_consts"):
            pending.extend(value.co_consts)
    return names


def _state_ui_inputs(system) -> dict[str, set[str]]:
    """The claim inputs of each state's unemployment insurance program."""

    inputs: dict[str, set[str]] = {}
    for name, variable in system.variables.items():
        if (
            _STATE_UI_INPUT.match(name)
            and not variable.formulas
            and not getattr(variable, "adds", None)
            and not getattr(variable, "subtracts", None)
        ):
            inputs.setdefault(name[:2], set()).add(name)
    return inputs


def test_live_engine_graph_has_only_structurally_blocked_ui_consumers() -> None:
    """``weeks_unemployed`` reaches two places: the count of months with
    unemployment compensation, and the state unemployment insurance programs,
    which policyengine-us 2.239.23 models for every state and DC (four states
    on 2.180.7)."""

    from policyengine_us import CountryTaxBenefitSystem

    system = CountryTaxBenefitSystem()
    programs = set(
        system.parameters("2026-01-01").gov.states.household[_MODELED_UI_PROGRAMS]
    )
    assert len(programs) == 51
    assert all(re.fullmatch(r"[a-z]{2}_ui", program) for program in programs)

    consumers = {
        name
        for name, variable in system.variables.items()
        for formula in variable.formulas.values()
        if _OUTPUT in _names_in_code(formula.__code__)
    }
    # Rhode Island's program reads the weeks through ri_ui_payable_weeks.
    assert consumers == (programs - {"ri_ui"}) | {
        "ct_ui_dependent_allowance",
        "il_ui_dependent_allowance",
        "md_ui_dependent_allowance",
        "me_ui_dependent_allowance",
        "oh_ui_dependents_count",
        "ri_ui_dependent_allowance",
        "ri_ui_payable_weeks",
        "unemployment_compensation_months",
    }
    weeks = system.variables[_OUTPUT]
    assert weeks.default_value == 0
    assert not weeks.formulas

    # Each program needs its own claim inputs (base period wages and the
    # like). No Microcosm source has them, and the pool's input manifest
    # declares every one of them absent.
    inputs = _state_ui_inputs(system)
    assert set(inputs) == {program[:2] for program in programs}
    lock = json.loads(
        files("microcosm.build.us").joinpath("engine_abi.lock.json").read_text()
    )
    provisions = {
        row["variable"]: row["provision"]
        for row in lock["remaining_stage_input_manifest"]["rows"]
        if row["consumer"] == "_simulation_projection"
    }
    names = set().union(*inputs.values())
    assert len(names) == 252
    assert {name: provisions.get(name) for name in names} == dict.fromkeys(
        names, "declared_absent_engine_input"
    )


def test_state_ui_programs_pay_nothing_without_their_claim_inputs() -> None:
    """Weeks and annual wages alone give no modeled benefit in any state, so a
    monetary probe of ``weeks_unemployed`` has nothing to measure yet. One
    Alaska claimant with claim inputs shows that the programs do pay."""

    from policyengine_us import CountryTaxBenefitSystem, Simulation

    parameters = CountryTaxBenefitSystem().parameters
    # The release year adds no state program at all.
    assert (
        list(parameters("2024-01-01").gov.states.household[_MODELED_UI_PROGRAMS]) == []
    )
    states = sorted(
        program[:2].upper()
        for program in parameters("2026-01-01").gov.states.household[
            _MODELED_UI_PROGRAMS
        ]
    )
    worker = {
        "age": {"2026": 40},
        "employment_income": {"2026": 20_000},
        _OUTPUT: {"2026": 26},
    }
    people = {f"worker_{state}": dict(worker) for state in states}
    people["claimant_AK"] = {
        **worker,
        "ak_ui_base_period_wages": {"2026": 10_000},
        "ak_ui_high_quarter_wages": {"2026": 4_000},
        "ak_ui_quarters_with_wages": {"2026": 3},
    }
    simulation = Simulation(
        situation={
            "people": people,
            "households": {
                f"household_{person}": {
                    "members": [person],
                    "state_code": {"2026": person[-2:]},
                }
                for person in people
            },
        }
    )

    weeks = simulation.calculate(_OUTPUT, 2026)
    np.testing.assert_array_equal(weeks, np.full(len(people), 26))
    benefits = simulation.calculate(_MODELED_UI_PROGRAMS, 2026)
    paid = dict(zip(people, benefits, strict=True))
    assert paid.pop("claimant_AK") > 0
    assert {person: amount for person, amount in paid.items() if amount} == {}
