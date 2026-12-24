"""Tests split from packages/microcosm-build/tests/test_us_relationship_inputs.py."""

# ruff: noqa: F403, F405
from test_support.microcosm_build.us_relationship_inputs import *


class TestCoverageAndExclusion:
    def test_restored_inputs_are_hard_release_requirements(self) -> None:
        manifest = load_release_input_coverage_manifest()
        assert set(_OUTPUTS) <= RESTORED_REFERENCE_ECPS_REQUIRED_INPUTS
        assert set(_OUTPUTS) <= set(US_RELEASE_REQUIRED_PERSON_SOURCE_COLUMNS)
        assert set(_OUTPUTS) <= manifest.required_columns
        assert set(_OUTPUTS).isdisjoint(manifest.reviewed_exclusions)

    def test_unmarried_partner_is_required_not_excluded(self) -> None:
        payload = json.loads(
            files("microcosm.build.us")
            .joinpath("ecps_parity_known_gaps.json")
            .read_text(encoding="utf-8")
        )
        assert _UNMARRIED_PARTNER not in payload["known_gaps"]

        manifest = load_release_input_coverage_manifest()
        assert _UNMARRIED_PARTNER in manifest.required_columns
        assert _UNMARRIED_PARTNER not in manifest.reviewed_exclusions


def test_policyengine_2_145_3_contract_and_live_bindings() -> None:
    from policyengine_us import CountryTaxBenefitSystem, Simulation

    assert version("policyengine-us") == "2.247.2"
    variables = CountryTaxBenefitSystem().variables
    for name in _OUTPUTS:
        variable = variables[name]
        assert variable.is_input_variable()
        assert variable.entity.key == "person"
        assert variable.value_type is bool
        assert variable.default_value is False
    assert str(variables[_HEAD].definition_period).lower() == "eternity"
    assert str(variables[_SEPARATED].definition_period).lower() == "year"
    assert str(variables[_SURVIVING].definition_period).lower() == "year"
    assert str(variables[_UNMARRIED_PARTNER].definition_period).lower() == "year"

    common = {
        "people": {
            "adult": {
                "age": {"2024": 40},
                "employment_income": {"2024": 50_000},
                "is_tax_unit_head": {"2024": True},
                _SURVIVING: {"2024": True},
            },
            "child": {
                "age": {"2024": 5},
                "is_tax_unit_dependent": {"2024": True},
            },
        },
        "tax_units": {"tax_unit": {"members": ["adult", "child"]}},
        "spm_units": {"spm_unit": {"members": ["adult", "child"]}},
        "households": {
            "household": {
                "members": ["adult", "child"],
                "state_code": {"2024": "CA"},
            }
        },
    }
    assert (
        Simulation(situation=common).calculate("filing_status", 2024).decode()[0].value
        == "Surviving spouse"
    )

    separated = json.loads(json.dumps(common))
    separated["people"]["adult"].pop(_SURVIVING)
    separated["people"]["adult"][_SEPARATED] = {"2024": True}
    assert (
        Simulation(situation=separated)
        .calculate("filing_status", 2024)
        .decode()[0]
        .value
        == "Head of household"
    )

    # One use of the input: the SPM childcare earnings cap counts an unmarried
    # partner of the reference person when there is no spouse. The engine also
    # reads it to decide who shares a child care bill when no one in the unit is
    # under 18, and who heads the family in Nebraska's child care subsidy.
    partnered = {
        "people": {
            "reference_person": {
                "age": {"2024": 35},
                "employment_income": {"2024": 40_000},
                "is_household_head": {"2024": True},
                "is_tax_unit_head": {"2024": True},
            },
            "partner": {
                "age": {"2024": 33},
                "employment_income": {"2024": 2_500},
                "is_tax_unit_head": {"2024": True},
                _UNMARRIED_PARTNER: {"2024": True},
            },
            "child": {"age": {"2024": 8}},
        },
        "tax_units": {
            "reference_unit": {"members": ["reference_person", "child"]},
            "partner_unit": {"members": ["partner"]},
        },
        "spm_units": {
            "spm_unit": {"members": ["reference_person", "partner", "child"]}
        },
        "households": {
            "household": {
                "members": ["reference_person", "partner", "child"],
                "state_code": {"2024": "CA"},
            }
        },
    }
    cap = "spm_unit_head_spouse_earned_cap"
    assert Simulation(situation=partnered).calculate(cap, 2024)[0] == 2_500
    unpartnered = json.loads(json.dumps(partnered))
    unpartnered["people"]["partner"].pop(_UNMARRIED_PARTNER)
    assert Simulation(situation=unpartnered).calculate(cap, 2024)[0] == 40_000
