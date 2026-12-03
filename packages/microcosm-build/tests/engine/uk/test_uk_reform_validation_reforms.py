"""UK-engine coverage for the reform validation's configured reforms.

Each HMRC ready-reckoner change must name parameters the pinned
policyengine-uk has, change them by the configured amount in the scored year
only, and read its budget effect from a yearly variable the engine defines.
"""

import pytest

from microcosm.build.uk_runtime.reform_validation import (
    UK_REFORM_VALIDATION_PERIOD,
    load_uk_reform_specs,
    uk_reform,
)


@pytest.fixture(scope="module")
def current_law():
    from policyengine_uk import CountryTaxBenefitSystem

    return CountryTaxBenefitSystem()


@pytest.mark.parametrize("spec", load_uk_reform_specs(), ids=lambda spec: spec.id)
def test_each_reform_changes_its_parameters_in_the_scored_year_only(spec, current_law):
    reformed = uk_reform(spec, current_law.parameters)(current_law)
    year = UK_REFORM_VALIDATION_PERIOD
    for path, change in spec.parameter_changes:
        before = current_law.parameters.get_child(path)
        after = reformed.parameters.get_child(path)
        for instant in (f"{year}-01-01", f"{year}-12-31"):
            assert after(instant) == pytest.approx(before(instant) + change)
        for instant in (f"{year - 1}-12-31", f"{year + 1}-01-01"):
            assert after(instant) == pytest.approx(before(instant))


@pytest.mark.parametrize("spec", load_uk_reform_specs(), ids=lambda spec: spec.id)
def test_each_budget_measure_is_a_yearly_engine_variable(spec, current_law):
    variable = current_law.variables.get(spec.measure)
    assert variable is not None
    assert variable.definition_period == "year"


def _small_national_frame():
    """Four invented households: a basic-rate earner, a higher-rate earner,
    an additional-rate earner and a working parent of three children."""

    import numpy as np
    import pandas as pd

    from microcosm.build.uk_runtime.national_frame import uk_national_frame
    from microcosm.frame import WeightKind

    person_households = [0, 1, 2, 3, 3, 3, 3]
    people = len(person_households)
    person = pd.DataFrame(
        {
            "person_id": np.arange(people, dtype=np.int64),
            "person_benunit_id": np.asarray(person_households, dtype=np.int64),
            "person_household_id": np.asarray(person_households, dtype=np.int64),
            "age": [30.0, 45.0, 52.0, 38.0, 9.0, 6.0, 3.0],
            "employment_income": [28_000.0, 70_000.0, 250_000.0, 34_000.0] + [0.0] * 3,
            "is_benunit_head": [True] * 4 + [False] * 3,
            "is_parent": [False] * 3 + [True] + [False] * 3,
        }
    )
    households = [0, 1, 2, 3]
    benunit = pd.DataFrame({"benunit_id": np.asarray(households, dtype=np.int64)})
    household = pd.DataFrame(
        {
            "household_id": np.asarray(households, dtype=np.int64),
            "household_weight": [1_000.0] * len(households),
            "region": ["NORTH_EAST", "LONDON", "SOUTH_EAST", "WALES"],
            "tenure_type": ["OWNED_OUTRIGHT"] * len(households),
            "council_tax": [1_400.0, 2_600.0, 3_200.0, 1_500.0],
            "rent": [0.0] * len(households),
            "main_residence_value": [150_000.0, 650_000.0, 1_200_000.0] + [210_000.0],
        }
    )
    return uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        time_period="2024",
        weight_kind=WeightKind.CALIBRATED,
    )


def test_the_simulator_scores_every_reform_on_a_written_national_file(tmp_path):
    import hashlib

    from microcosm.build.uk_runtime import measure_simulation
    from microcosm.build.uk_runtime.reform_validation import (
        uk_reform_validation_failures,
        uk_reform_validation_payload,
        uk_reform_validation_simulator,
    )

    path = tmp_path / "microcosm_uk_2024_25.h5"
    measure_simulation.write_uk_national_frame(_small_national_frame(), path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    specs = load_uk_reform_specs()
    payload = uk_reform_validation_payload(
        specs=specs,
        simulate=uk_reform_validation_simulator(path, specs=specs),
        release_id="microcosm-uk-2024-25-national",
        dataset_filename=path.name,
        dataset_sha256=digest,
    )
    assert uk_reform_validation_failures(payload, dataset_sha256=digest) == []
    effects = {
        row["id"]: row["microcosm"]["budget_effect"] for row in payload["reforms"]
    }
    # Each rate rise raises revenue from the earners it reaches; a higher
    # allowance costs revenue.
    assert effects["uk_basic_rate_plus_1p"] > 0
    assert effects["uk_higher_rate_plus_1p"] > 0
    assert effects["uk_additional_rate_plus_1p"] > 0
    assert effects["uk_ni_class_1_employee_main_rate_plus_1pp"] > 0
    assert effects["uk_personal_allowance_plus_100"] < 0
