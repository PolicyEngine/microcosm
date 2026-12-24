"""Tests split from packages/microcosm-build/tests/test_us_fiscal_targets.py."""

# ruff: noqa: F403, F405
from test_support.microcosm_build.us_fiscal_targets import *


def test_obbba_no_tax_channels_are_absent_from_2024_law_deduction_lists() -> None:
    # The jct.obbba_title_vii parity fence and the inert-compile test above
    # rest on one engine premise: at the 2024 target period the
    # qualified-overtime and qualified-tips deductions do not exist in law
    # (tyba 12/31/24, in force TY2025-TY2028 only), so a neutralize-variable
    # income-tax delta is structurally zero. Pin that premise to the locked
    # policyengine-us so a version bump that moves the provision window
    # breaks this test instead of silently invalidating the fence.
    #
    # policyengine-us 2.2.1 kept both deductions out of the deduction lists
    # outside TY2025-TY2028. policyengine-us 2.145.3 lists them in every year
    # and gates each with its own in_effect parameter (false before 2025, true
    # for 2025-2028, false from 2029; Pub. L. 119-21 secs. 70201-70202), so
    # the window is pinned through that gate when the deduction is listed.
    __import__("policyengine_us")
    from policyengine_us import CountryTaxBenefitSystem

    parameters = CountryTaxBenefitSystem().parameters
    gates = {
        "overtime_income_deduction": parameters.gov.irs.deductions.overtime_income,
        "tip_income_deduction": parameters.gov.irs.deductions.tip_income,
    }

    def applies(list_name: str, deduction: str, instant: str) -> bool:
        node = getattr(parameters.gov.irs.deductions, list_name)
        return deduction in node(instant) and bool(gates[deduction].in_effect(instant))

    for list_name in ("deductions_if_itemizing", "deductions_if_not_itemizing"):
        for deduction in gates:
            assert not applies(list_name, deduction, "2024-01-01"), (
                list_name,
                deduction,
            )
            for instant in ("2025-01-01", "2026-01-01", "2028-01-01"):
                assert applies(list_name, deduction, instant), (
                    list_name,
                    deduction,
                    instant,
                )
            assert not applies(list_name, deduction, "2029-01-01"), (
                list_name,
                deduction,
            )


def test_m_chip_state_set_matches_engine_separate_chip_child_limits() -> None:
    """Two-way engine consistency for the #321 state set.

    PolicyEngine-US marks a state that runs no statewide separate CHIP for
    children with a -inf ``gov.hhs.chip.child.income_limit``; its children are
    covered through Medicaid (M-CHIP), so ``chip_enrolled`` there can come only
    from the pregnancy paths and, in California, from the county program that
    the next test covers. That -inf set must equal ``_M_CHIP_STATE_FIPS`` plus
    one reviewed carve-out: Rhode Island ("44") has a -inf child limit
    but sits outside the #321 set, so its CHIP row stays on the surface (the
    pinned feed's 2024-12 RI CHIP count is 0, the month RI did not report
    Medicaid enrollment either per the #386 substitution register; 2025-12
    is 33,661).
    An engine bump that adds or removes a -inf state fails here, so the set
    is re-reviewed instead of silently drifting from the engine.
    """
    from policyengine_us import CountryTaxBenefitSystem

    limits = (
        CountryTaxBenefitSystem()
        .parameters("2024-01-01")
        .gov.hhs.chip.child.income_limit
    )
    no_separate_child_chip = {
        state_fips
        for state_fips, postal in US_STATE_FIPS_TO_POSTAL.items()
        if limits[postal.upper()] == -math.inf
    }
    reviewed_carve_outs = {"44"}
    assert no_separate_child_chip == _M_CHIP_STATE_FIPS | reviewed_carve_outs
    assert not reviewed_carve_outs & _M_CHIP_STATE_FIPS


def test_california_children_reach_chip_only_in_the_county_program() -> None:
    """California (FIPS 06) is in the #321 set, yet some of its children are in CHIP.

    The statewide child limit is -inf, but the engine puts children in San
    Francisco, San Mateo and Santa Clara counties in a separate CHIP
    (``CHILD_CCHIP``) up to 322% of poverty. At about 300% of poverty, an
    eight-year-old in Santa Clara County is in ``chip_enrolled``, and the same
    child in Alameda County is in neither CHIP nor Medicaid. The state stays in
    the set because CMS's CHIP count there is mostly M-CHIP children.
    """
    from policyengine_us import Simulation
    from policyengine_us.system import system

    limits = system.parameters.gov.hhs.chip.child.income_limit
    assert limits("2025-01-01")["CA"] == -math.inf
    assert "06" in _M_CHIP_STATE_FIPS

    counties = ("SANTA_CLARA_COUNTY_CA", "ALAMEDA_COUNTY_CA")
    members = {
        county: [f"{role}_{county}" for role in ("parent", "spouse", "child")]
        for county in counties
    }
    simulation = Simulation(
        situation={
            "people": {
                name: person
                for parent, spouse, child in members.values()
                for name, person in {
                    parent: {
                        "age": {"2025": 35},
                        "employment_income": {"2025": 80_000},
                    },
                    spouse: {"age": {"2025": 35}},
                    child: {"age": {"2025": 8}},
                }.items()
            },
            "marital_units": {
                f"marital_unit_{people[0]}": {"members": people}
                for family in members.values()
                for people in (family[:2], family[2:])
            },
            **{
                group: {
                    f"{group}_{county}": {"members": members[county]}
                    for county in counties
                }
                for group in ("tax_units", "spm_units", "families")
            },
            "households": {
                f"household_{county}": {
                    "members": members[county],
                    "state_code": {"2025": "CA"},
                    "county_str": {"2025": county},
                }
                for county in counties
            },
        }
    )
    children = [2, 5]
    categories = simulation.calculate("chip_category", 2025).decode_to_str()
    assert list(categories[children]) == ["CHILD_CCHIP", "NONE"]
    assert list(simulation.calculate("chip_enrolled", 2025)[children]) == [True, False]
    assert not simulation.calculate("medicaid_enrolled", 2025)[children].any()


def test_oregon_children_moved_from_separate_chip_to_medicaid_in_2024() -> None:
    """Oregon (FIPS 41) joined the #321 set with policyengine-us 2.239.23.

    From 2024-01-01 the engine ends Oregon's separate CHIP for children and
    covers them through Medicaid up to the same 305% of poverty. A child at
    about 170% of poverty is then in ``medicaid_enrolled``, not in the
    ``chip_enrolled`` that a CMS CHIP row would bind. In Texas, which runs a
    separate CHIP, the same child is in ``chip_enrolled``.
    """
    from policyengine_us import Simulation
    from policyengine_us.system import system

    limits = system.parameters.gov.hhs.chip.child.income_limit
    assert limits("2023-12-31")["OR"] == pytest.approx(3.05)
    assert limits("2024-01-01")["OR"] == -math.inf
    assert "41" in _M_CHIP_STATE_FIPS

    states = ("OR", "TX")
    simulation = Simulation(
        situation={
            "people": {
                name: person
                for state in states
                for name, person in {
                    f"parent_{state}": {
                        "age": {"2024": 35},
                        "employment_income": {"2024": 35_000},
                    },
                    f"child_{state}": {"age": {"2024": 8}},
                }.items()
            },
            **{
                group: {
                    f"{group}_{state}": {
                        "members": [f"parent_{state}", f"child_{state}"]
                    }
                    for state in states
                }
                for group in ("tax_units", "spm_units", "families")
            },
            "households": {
                f"household_{state}": {
                    "members": [f"parent_{state}", f"child_{state}"],
                    "state_code": {"2024": state},
                }
                for state in states
            },
        }
    )
    children = [1, 3]
    assert list(simulation.calculate("medicaid_enrolled", 2024)[children]) == [
        True,
        False,
    ]
    assert list(simulation.calculate("chip_enrolled", 2024)[children]) == [False, True]


def test_medicare_part_b_premium_target_variable_is_enrollment_gated() -> None:
    """The locked engine's premiums-from-enrollees variable (microcosm#1206).

    The target binds ``gross_medicare_part_b_premium_if_enrolled``. Pin that it
    exists in the locked policyengine-us as a person-level annual amount gated
    on ``medicare_enrolled``, and that the variable it replaced is gated only
    on eligibility, so an engine bump that moves either gate re-opens the
    mapping review.
    """
    from policyengine_us import CountryTaxBenefitSystem

    base_variable, family, _ = fiscal_targets.DIRECT_LEDGER_TARGETS[
        ("cms_medicare", "actual_amount", "premiums_from_enrollees")
    ]
    assert family == "cms_medicare"
    variables = CountryTaxBenefitSystem().variables
    enrolled = variables[base_variable]
    assert base_variable == "gross_medicare_part_b_premium_if_enrolled"
    assert enrolled.entity.key == "person"
    assert enrolled.definition_period == "year"
    # policyengine-us 2.145.3 charges the Part B premium to Part B enrollees.
    assert enrolled.defined_for == "medicare_part_b_enrolled"
    assert variables["gross_medicare_part_b_premium"].defined_for == (
        "is_medicare_eligible"
    )
