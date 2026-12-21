"""The main-home SDLT schedule against the installed policyengine-uk.

The purchase probability's report charges each home at the schedule
``sdlt_main_home_charges`` reads from the engine (microcosm#1521). Here the
schedule's arithmetic is held to the engine's own scales and to the engine's
variable on a simulated purchase, at the facts' year and at the next one. The
next year's schedule differs (the thresholds of 1 April 2025); the report
charges the price bands at or below the claim window at the calibration
year's schedule.
"""

from __future__ import annotations

import numpy as np
import pytest

from microcosm.build.uk_runtime.purchase_probability import (
    CHARGES_PERIOD,
    FIRST_PURCHASE_CLAIM_WINDOW,
    PRICE_BAND_UPPER_BOUNDS,
)
from microcosm.build.uk_runtime.sdlt_main_home_charges import (
    ENGINE_SCHEDULE_PATH,
    engine_main_home_charge_schedule,
)


@pytest.fixture(scope="module")
def system():
    from policyengine_uk import CountryTaxBenefitSystem

    return CountryTaxBenefitSystem()


def _prices(schedule) -> np.ndarray:
    """Every threshold and bound, a pound either side of each, and prices
    between and above them."""

    edges = np.array(
        sorted(
            {
                *schedule.first_buyer_thresholds,
                *schedule.other_buyer_thresholds,
                schedule.first_buyer_maximum,
                *PRICE_BAND_UPPER_BOUNDS,
                *FIRST_PURCHASE_CLAIM_WINDOW,
            }
        )
    )
    spread = np.linspace(0.0, 2.5 * edges.max(), 101)
    return np.unique(np.concatenate([edges, edges + 1.0, edges[1:] - 1.0, spread]))


_PERIODS = (CHARGES_PERIOD, CHARGES_PERIOD + 1)


def test_the_two_years_schedules_differ(system) -> None:
    facts_year, later = (
        engine_main_home_charge_schedule(period, system) for period in _PERIODS
    )
    assert facts_year.payload() != {**later.payload(), "period": facts_year.period}


@pytest.mark.parametrize("period", _PERIODS)
def test_the_schedule_charges_as_the_engines_scales_do(system, period) -> None:
    schedule = engine_main_home_charge_schedule(period, system)
    assert schedule.period == period
    node = system.parameters(f"{period}-01-01")
    for part in ENGINE_SCHEDULE_PATH.split("."):
        node = getattr(node, part)
    prices = _prices(schedule)
    first, other = schedule.charges(prices)
    assert other == pytest.approx(node.subsequent.calc(prices))
    relieved = prices <= node.first.max
    assert relieved.any() and (~relieved).any()
    assert first == pytest.approx(
        np.where(relieved, node.first.rate.calc(prices), node.subsequent.calc(prices))
    )


@pytest.mark.parametrize("period", _PERIODS)
def test_the_schedule_charges_as_the_engines_variable_does(system, period) -> None:
    """One household per price buys its main home in England, once as a
    first-time buyer and once not: the engine's residential SDLT is the
    schedule's charge."""

    from policyengine_uk import Simulation

    schedule = engine_main_home_charge_schedule(period, system)
    prices = _prices(schedule)[::7]
    first, other = schedule.charges(prices)
    for is_first, expected in ((True, first), (False, other)):
        situation = {
            "people": {f"p{i}": {"age": {period: 40}} for i in range(len(prices))},
            "benunits": {f"b{i}": {"members": [f"p{i}"]} for i in range(len(prices))},
            "households": {
                f"h{i}": {
                    "members": [f"p{i}"],
                    "region": {period: "LONDON"},
                    "main_residence_value": {period: float(price)},
                    "property_purchased": {period: True},
                    "main_residential_property_purchased_is_first_home": {
                        period: is_first
                    },
                }
                for i, price in enumerate(prices)
            },
        }
        simulation = Simulation(situation=situation)
        charged = simulation.calculate(
            "sdlt_on_residential_property_transactions", period
        )
        assert np.asarray(charged) == pytest.approx(expected, abs=0.01)


def test_a_missing_schedule_is_refused_as_a_value_error() -> None:
    class Empty:
        def parameters(self, instant):
            return object()

    with pytest.raises(ValueError, match="no main-home SDLT schedule"):
        engine_main_home_charge_schedule(CHARGES_PERIOD, Empty())
