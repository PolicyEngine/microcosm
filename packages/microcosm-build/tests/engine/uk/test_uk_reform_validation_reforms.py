"""UK-engine coverage for the reform validation's configured reforms.

Each HMRC ready-reckoner change must name parameters the pinned
policyengine-uk has, change them by the configured amount in the scored year
only, and read its budget effect from a yearly variable the engine defines.
The parameters are read from the copy of a current-law simulation that the
simulator scores each reform on (:func:`uk_reformed_copy`), and the
simulator's totals must equal those of a simulation built with the reform.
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


def _reformed_parameters(spec, current_law):
    """The parameters of the reformed copy of a one-person current-law
    simulation, made as the simulator makes the copy it scores."""

    from policyengine_uk import Simulation

    from microcosm.build.uk_runtime.reform_validation import uk_reformed_copy

    situation = {
        "people": {"adult": {"age": {str(UK_REFORM_VALIDATION_PERIOD): 40}}},
        "benunits": {"benunit": {"members": ["adult"]}},
        "households": {"household": {"members": ["adult"]}},
    }
    simulation = Simulation(situation=situation)
    reformed = uk_reformed_copy(simulation, spec, current_law.parameters)
    # The copy has its own parameters: current law's are unchanged.
    for path, _ in spec.parameter_changes:
        assert simulation.tax_benefit_system.parameters.get_child(path)(
            f"{UK_REFORM_VALIDATION_PERIOD}-06-01"
        ) == current_law.parameters.get_child(path)(
            f"{UK_REFORM_VALIDATION_PERIOD}-06-01"
        )
    return reformed.tax_benefit_system.parameters


@pytest.mark.parametrize("spec", load_uk_reform_specs(), ids=lambda spec: spec.id)
def test_each_reform_changes_its_parameters_in_the_scored_year_only(spec, current_law):
    reformed = _reformed_parameters(spec, current_law)
    year = UK_REFORM_VALIDATION_PERIOD
    for path, change in spec.parameter_changes:
        before = current_law.parameters.get_child(path)
        after = reformed.get_child(path)
        for instant in (f"{year}-01-01", f"{year}-12-31"):
            assert after(instant) == pytest.approx(before(instant) + change)
        for instant in (f"{year - 1}-12-31", f"{year + 1}-01-01"):
            assert after(instant) == pytest.approx(before(instant))


@pytest.mark.parametrize("spec", load_uk_reform_specs(), ids=lambda spec: spec.id)
def test_each_budget_measure_is_a_yearly_engine_variable(spec, current_law):
    variable = current_law.variables.get(spec.measure)
    assert variable is not None
    assert variable.definition_period == "year"


def test_the_additional_rate_reform_raises_every_band_from_the_additional_rate(
    current_law,
):
    """policyengine-uk's rUK scale has a band from £10m that current law holds
    at the additional rate; HMRC's +1p reaches income in it too."""

    (spec,) = [
        spec
        for spec in load_uk_reform_specs()
        if spec.id == "uk_additional_rate_plus_1p"
    ]
    reformed = _reformed_parameters(spec, current_law)
    instant = f"{UK_REFORM_VALIDATION_PERIOD}-01-01"
    before = current_law.parameters.get_child("gov.hmrc.income_tax.rates.uk")
    after = reformed.get_child("gov.hmrc.income_tax.rates.uk")
    additional = before.brackets[2].rate(instant)
    raised = [
        index
        for index, bracket in enumerate(before.brackets)
        if index >= 2
        and after.brackets[index].rate(instant)
        == pytest.approx(bracket.rate(instant) + 0.01)
    ]
    held_at_additional = [
        index
        for index, bracket in enumerate(before.brackets)
        if index >= 2 and bracket.rate(instant) == pytest.approx(additional)
    ]
    assert len(held_at_additional) > 1
    assert raised == held_at_additional


def _small_national_frame():
    """Five invented households: a basic-rate earner, a higher-rate earner,
    an additional-rate earner, a working parent of three children and an
    earner of £20m, above the rUK scale's £10m band."""

    import numpy as np
    import pandas as pd

    from microcosm.build.uk_runtime.national_frame import uk_national_frame
    from microcosm.frame import WeightKind

    person_households = [0, 1, 2, 3, 3, 3, 3, 4]
    people = len(person_households)
    person = pd.DataFrame(
        {
            "person_id": np.arange(people, dtype=np.int64),
            "person_benunit_id": np.asarray(person_households, dtype=np.int64),
            "person_household_id": np.asarray(person_households, dtype=np.int64),
            "age": [30.0, 45.0, 52.0, 38.0, 9.0, 6.0, 3.0, 60.0],
            "employment_income": [28_000.0, 70_000.0, 250_000.0, 34_000.0]
            + [0.0] * 3
            + [20_000_000.0],
            "is_benunit_head": [True] * 4 + [False] * 3 + [True],
            "is_parent": [False] * 3 + [True] + [False] * 4,
        }
    )
    households = [0, 1, 2, 3, 4]
    benunit = pd.DataFrame({"benunit_id": np.asarray(households, dtype=np.int64)})
    household = pd.DataFrame(
        {
            "household_id": np.asarray(households, dtype=np.int64),
            "household_weight": [1_000.0] * len(households),
            "region": ["NORTH_EAST", "LONDON", "SOUTH_EAST", "WALES", "LONDON"],
            "tenure_type": ["OWNED_OUTRIGHT"] * len(households),
            "council_tax": [1_400.0, 2_600.0, 3_200.0, 1_500.0, 4_000.0],
            "rent": [0.0] * len(households),
            "main_residence_value": [150_000.0, 650_000.0, 1_200_000.0]
            + [210_000.0, 6_000_000.0],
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
    # Each household weighs 1,000. +1p on all the £20m earner's income above
    # the additional-rate threshold raises more than 1p on £15m for each;
    # leaving the band from £10m at 45% would raise about 1p on £10m.
    assert effects["uk_additional_rate_plus_1p"] > 0.01 * 15_000_000 * 1_000
    # The parent of three receives the subsequent-child rate twice.
    assert effects["uk_child_benefit_subsequent_child_plus_1_per_week"] < 0
    assert (
        uk_reform_validation_failures(
            payload,
            dataset_sha256=digest,
            release_id="microcosm-uk-2024-25-national",
        )
        == []
    )


def test_the_simulator_loads_the_file_once_and_matches_a_reformed_build(
    tmp_path, monkeypatch, current_law
):
    """Each reform is scored on a copy of one current-law simulation of the
    file, and its total equals, to the penny, that of a simulation of the
    file built with the reform."""

    import policyengine_uk

    from microcosm.build.uk_runtime import measure_simulation
    from microcosm.build.uk_runtime.reform_validation import (
        uk_reform_validation_simulator,
    )
    from microcosm.frame.adapters.policyengine_uk import uk_whole_rebalancing_years

    path = tmp_path / "microcosm_uk_2024_25.h5"
    measure_simulation.write_uk_national_frame(_small_national_frame(), path)
    built_with = []
    engine_microsimulation = policyengine_uk.Microsimulation

    class CountingMicrosimulation(engine_microsimulation):
        def __init__(self, *args, **kwargs):
            built_with.append(kwargs.get("reform"))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(policyengine_uk, "Microsimulation", CountingMicrosimulation)
    specs = load_uk_reform_specs()
    simulate = uk_reform_validation_simulator(path, specs=specs)
    current = simulate(None)
    scored = {spec.id: simulate(spec)[spec.measure] for spec in specs}
    assert built_with == [None]
    monkeypatch.undo()

    with uk_whole_rebalancing_years():
        rebuilt_current_law = engine_microsimulation(dataset=str(path))
    for measure, value in current.items():
        expected = float(
            rebuilt_current_law.calculate(measure, UK_REFORM_VALIDATION_PERIOD).sum()
        )
        assert value == pytest.approx(expected, abs=0.01), measure
    for spec in specs:
        with uk_whole_rebalancing_years():
            rebuilt = engine_microsimulation(
                dataset=str(path), reform=uk_reform(spec, current_law.parameters)
            )
        expected = float(
            rebuilt.calculate(spec.measure, UK_REFORM_VALIDATION_PERIOD).sum()
        )
        assert scored[spec.id] == pytest.approx(expected, abs=0.01), spec.id
