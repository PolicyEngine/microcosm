"""Check all 51 program periods and annual reconciliation on invented SPM units, without the model."""
from types import SimpleNamespace

import numpy as np
import pytest

from payable import PAYABLE, programs, shares

ANNUAL = ("ca_tanf", "co_tanf", "nc_tanf")
MONTHLY = tuple(f"monthly_{i}" for i in range(48))
STATE_TANF_VARIABLES = (*ANNUAL, *MONTHLY)


def formula():
    return STATE_TANF_VARIABLES


class Payments:
    def __init__(self):
        variables = {
            name: SimpleNamespace(
                definition_period="month" if name in MONTHLY else "year",
                entity=SimpleNamespace(key="spm_unit"),
            )
            for name in (*STATE_TANF_VARIABLES, PAYABLE, "tanf")
        }
        variables[PAYABLE].formulas = {"2024": formula}
        self.tax_benefit_system = SimpleNamespace(variables=variables)
        self.calls = []
        # One family per program, plus a family that is never eligible.
        self.months = np.array([12] * 3 + list(range(1, 13)) * 4 + [0])
        self.payable = 100.0 * self.months

    def calculate(self, name, period):
        assert name in STATE_TANF_VARIABLES
        self.calls.append((name, period))
        result = np.zeros_like(self.payable)
        i = STATE_TANF_VARIABLES.index(name)
        if name in ANNUAL:
            assert period == 2024
            result[i] = 1200
        else:
            month = int(period.split("-")[1])
            assert 1 <= month <= 12 and period == f"2024-{month:02d}"
            if month <= self.months[i]:
                result[i] = 100
        return result


def test_all_state_periods():
    sim = Payments()
    np.testing.assert_array_equal(shares(sim, sim.payable), sim.months / 12)
    assert len(sim.calls) == len(set(sim.calls)) == 3 + 48 * 12


def test_declarative_components():
    sim = Payments()
    var = sim.tax_benefit_system.variables[PAYABLE]
    var.adds = STATE_TANF_VARIABLES
    del var.formulas
    np.testing.assert_array_equal(shares(sim, sim.payable), sim.months / 12)
    var.adds = var.adds[:-1]
    with pytest.raises(AssertionError):
        programs(sim.tax_benefit_system.variables)


@pytest.mark.parametrize("name", ("ca_tanf", "monthly_0", PAYABLE, "tanf"))
def test_wrong_period(name):
    variables = Payments().tax_benefit_system.variables
    variables[name].definition_period = "year" if name in MONTHLY else "month"
    with pytest.raises(AssertionError):
        programs(variables)


def test_wrong_annual_dollars():
    sim = Payments()
    sim.payable[3] += 1
    with pytest.raises(AssertionError):
        shares(sim, sim.payable)
