"""Exercise the SOI binding against the installed US engine."""

import numpy as np

from microcosm.build.us_runtime import SOI_VARIABLE_MAP


def test_joint_return_with_one_earner_and_working_dependents():
    from policyengine_us import Simulation

    def worker(age, wage, traditional=0, roth=0):
        return {
            "age": {2024: age},
            "employment_income": {2024: wage},
            "traditional_401k_contributions": {2024: traditional},
            "roth_401k_contributions": {2024: roth},
        }

    people = {
        "head": worker(42, 60_000, traditional=5_000),
        "spouse": worker(41, 0),
        "teen": worker(17, 3_000, roth=500),
        "child": worker(16, 500, traditional=600),
    }
    situation = {
        "people": people,
        "tax_units": {
            "unit": {"members": list(people), "filing_status": {2024: "JOINT"}}
        },
        "marital_units": {
            "couple": {"members": ["head", "spouse"]},
            "teen": {"members": ["teen"]},
            "child": {"members": ["child"]},
        },
        "families": {"family": {"members": list(people)}},
        "spm_units": {"spm": {"members": list(people)}},
        "households": {
            "home": {"members": list(people), "state_code_str": {2024: "CA"}}
        },
    }
    sim = Simulation(situation=situation)
    wage = SOI_VARIABLE_MAP["employment_income"]
    # 60,000 - 5,000, Roth stays in wages, and the floor applies per person.
    np.testing.assert_array_equal(
        sim.calculate(wage, 2024), [55_000.0000, 0.0000, 3_000.0000, 0.0000]
    )
    np.testing.assert_array_equal(
        sim.calculate(wage, 2024, map_to="tax_unit"), [58_000.0000]
    )
