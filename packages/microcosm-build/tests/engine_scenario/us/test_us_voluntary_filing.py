"""Tests split from packages/microcosm-build/tests/test_us_voluntary_filing.py."""

# ruff: noqa: F403, F405
from test_support.microcosm_build.us_voluntary_filing import *


def test_policyengine_2_145_3_contract_and_aca_ptc_neutralization() -> None:
    from policyengine_us import CountryTaxBenefitSystem, Simulation

    from microcosm.build.us_runtime.reform_coverage_smoke import _build_reform

    assert version("policyengine-us") == "2.239.23"
    variable = CountryTaxBenefitSystem().variables[_OUTPUT]
    assert variable.is_input_variable()
    assert variable.entity.key == "tax_unit"
    assert variable.value_type is bool
    assert variable.default_value is False

    situation = {
        "people": {
            "adult": {
                "age": {2024: 45},
                # Isolate the filing gate from unrelated ACA eligibility facts.
                "is_aca_ptc_eligible": {2024: True},
            }
        },
        "tax_units": {
            "unit": {
                "members": ["adult"],
                "filing_status": {2024: "SINGLE"},
                _OUTPUT: {2024: True},
                "tax_unit_is_required_to_file": {2024: False},
                # policyengine-us 2.145.3 lets a tax unit that takes up ACA
                # coverage claim the credit without filing for another reason
                # (files_return_for_aca_ptc), so the voluntary-filing gate
                # binds on a unit that does not take it up.
                "takes_up_aca_if_eligible": {2024: False},
                "eligible_for_refundable_credits": {2024: False},
                "would_file_if_eligible_for_refundable_credit": {2024: False},
                "slcsp": {"2024-01": 11_600},
                "aca_magi": {2024: 0},
                "aca_required_contribution_percentage": {2024: 0},
            }
        },
        "families": {"family": {"members": ["adult"]}},
        "spm_units": {"spm": {"members": ["adult"]}},
        "households": {
            "household": {
                "members": ["adult"],
                "state_code_str": {2024: "CA"},
            }
        },
        "marital_units": {"marital": {"members": ["adult"]}},
    }
    probe = next(
        probe
        for probe in us_release_reform_coverage_probes()
        if probe.id == "voluntary_filing_aca_ptc_neutralization"
    )
    assert probe.neutralized_variable == _OUTPUT
    assert probe.binding_inputs == (_OUTPUT,)
    assert probe.budget_measure == "aca_ptc"
    assert probe.min_abs_effect == 100_000_000.0
    baseline = Simulation(situation=situation)
    neutralized = Simulation(situation=situation, reform=_build_reform(probe))
    assert baseline.calculate("tax_unit_is_filer", 2024)[0]
    assert not neutralized.calculate("tax_unit_is_filer", 2024)[0]
    assert baseline.calculate("aca_ptc", 2024)[0] == pytest.approx(11_600.0)
    assert neutralized.calculate("aca_ptc", 2024)[0] == 0.0
    # The credit a household receives is assigned_aca_ptc (aca_ptc times
    # take-up), which the neutralization cannot move: the probe measures the
    # pre-take-up credit, which shows the filing leaf binds.
    assert baseline.calculate("assigned_aca_ptc", 2024)[0] == 0.0
    assert neutralized.calculate("assigned_aca_ptc", 2024)[0] == 0.0


@pytest.mark.parametrize("stored", [False, True])
def test_a_file_without_price_response_inputs_files_on_its_stored_flag(stored) -> None:
    """The SOI filer check reads a file that holds none of these inputs, so the
    engine must then decide on the stored take-up flag. It decides on the draw
    only when a file holds one."""
    from policyengine_us import Simulation

    from microcosm.data.us_engine_variables import (
        ACA_PRICE_RESPONSE_INPUTS,
        SOI_FILER_VARIABLE,
    )

    draw, probability, share, coshare = ACA_PRICE_RESPONSE_INPUTS

    def files(*, credit: bool = True, **inputs: float) -> bool:
        members = {"members": ["adult"]}
        unit = {
            "filing_status": "SINGLE",
            _OUTPUT: False,
            "tax_unit_is_required_to_file": False,
            "eligible_for_refundable_credits": False,
            "would_file_if_eligible_for_refundable_credit": False,
            "takes_up_aca_if_eligible": stored,
            "aca_magi": 0,
            "aca_required_contribution_percentage": 0,
            **inputs,
        }
        simulation = Simulation(
            situation={
                "people": {
                    "adult": {"age": {2024: 45}, "is_aca_ptc_eligible": {2024: credit}}
                },
                "tax_units": {
                    "unit": {
                        **members,
                        "slcsp": {"2024-01": 11_600},
                        **{name: {2024: value} for name, value in unit.items()},
                    }
                },
                "families": {"family": members},
                "spm_units": {"spm": members},
                "households": {
                    "household": {**members, "state_code_str": {2024: "CA"}}
                },
                "marital_units": {"marital": members},
            }
        )
        return bool(simulation.calculate(SOI_FILER_VARIABLE, 2024)[0])

    # The credit covers the whole premium, so a reference year with a zero
    # share and a zero co-share leaves the reference probability unchanged.
    anchors = {probability: 0.5, share: 0.0, coshare: 0.0}
    assert files() is stored
    assert files(**{draw: -1.0}) is stored
    assert files(**anchors) is stored
    assert files(**anchors, **{draw: 0.2}) is True
    assert files(**anchors, **{draw: 0.8}) is False
    # Taking up coverage without a credit is not a reason to file.
    assert files(credit=False) is False
    assert files(credit=False, **anchors, **{draw: 0.2}) is False
