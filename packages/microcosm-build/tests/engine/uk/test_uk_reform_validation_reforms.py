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
