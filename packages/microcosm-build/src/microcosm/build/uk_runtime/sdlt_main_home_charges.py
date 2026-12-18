"""The engine's SDLT schedule for a main home, as plain data (microcosm#1521).

The main-home purchase probability's report compares expected SDLT with
HMRC's receipts (:mod:`~microcosm.build.uk_runtime.purchase_probability`).
The charge on a home is the rules engine's: this module reads the engine's
own residential schedule for a main home at one period and holds it as
thresholds and rates, which the report records. No rate or threshold is
written here.

The arithmetic is the engine's
(``sdlt_on_residential_property_transactions``): a marginal-rate scale on the
price; a first-time buyer takes the relief's scale where the price is at or
below the relief's maximum, and the other buyers' scale above it. An
engine-side test holds :meth:`MainHomeChargeSchedule.charges` to the engine's
own scales.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "ENGINE_SCHEDULE_PATH",
    "MainHomeChargeSchedule",
    "engine_main_home_charge_schedule",
]

#: The engine's parameter node for a residential purchase of a main home.
ENGINE_SCHEDULE_PATH = "gov.hmrc.stamp_duty.residential.purchase.main"
_FIELDS = (
    "first_buyer_thresholds",
    "first_buyer_rates",
    "other_buyer_thresholds",
    "other_buyer_rates",
)


def _marginal(
    prices: np.ndarray, thresholds: tuple[float, ...], rates: tuple[float, ...]
) -> np.ndarray:
    """A marginal-rate scale's charge: each rate on the part of the price
    between its threshold and the next."""

    charge = np.zeros(len(prices))
    uppers = (*thresholds[1:], math.inf)
    for lower, upper, rate in zip(thresholds, uppers, rates, strict=True):
        charge += rate * np.clip(prices - lower, 0.0, upper - lower)
    return charge


@dataclass(frozen=True)
class MainHomeChargeSchedule:
    """The two scales for a main home at ``period`` and the relief's maximum."""

    period: int
    first_buyer_thresholds: tuple[float, ...]
    first_buyer_rates: tuple[float, ...]
    first_buyer_maximum: float
    other_buyer_thresholds: tuple[float, ...]
    other_buyer_rates: tuple[float, ...]

    def __post_init__(self) -> None:
        if type(self.period) is not int:
            raise ValueError("The schedule's period must be a year.")
        for name in _FIELDS:
            values = tuple(float(value) for value in getattr(self, name))
            if not values or not all(
                math.isfinite(value) and value >= 0 for value in values
            ):
                raise ValueError(f"{name} must be finite and nonnegative.")
            object.__setattr__(self, name, values)
        for kind in ("first_buyer", "other_buyer"):
            thresholds = getattr(self, f"{kind}_thresholds")
            if len(thresholds) != len(getattr(self, f"{kind}_rates")):
                raise ValueError(f"The {kind} thresholds and rates do not align.")
            if thresholds[0] != 0 or any(
                low >= high for low, high in itertools.pairwise(thresholds)
            ):
                raise ValueError(f"The {kind} thresholds must rise from zero.")
        maximum = float(self.first_buyer_maximum)
        if not (math.isfinite(maximum) and maximum > 0):
            raise ValueError("The relief's maximum price must be positive.")
        object.__setattr__(self, "first_buyer_maximum", maximum)

    def charges(self, prices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The charge on each price as a first-time buyer and as any other
        buyer of a main home."""

        prices = np.asarray(prices, dtype=float)
        other = _marginal(prices, self.other_buyer_thresholds, self.other_buyer_rates)
        relieved = _marginal(
            prices, self.first_buyer_thresholds, self.first_buyer_rates
        )
        return np.where(prices <= self.first_buyer_maximum, relieved, other), other

    def payload(self) -> dict[str, Any]:
        """The schedule as the report records it."""

        return {
            "period": self.period,
            "first_buyer_maximum": self.first_buyer_maximum,
            **{name: list(getattr(self, name)) for name in _FIELDS},
        }


def engine_main_home_charge_schedule(
    period: int, system: Any | None = None
) -> MainHomeChargeSchedule:
    """The schedule at ``period``'s January-first instant, read from
    ``system``, by default the installed engine's."""

    if system is None:
        from policyengine_uk import CountryTaxBenefitSystem

        system = CountryTaxBenefitSystem()
    node = system.parameters(f"{int(period)}-01-01")
    try:
        for part in ENGINE_SCHEDULE_PATH.split("."):
            node = getattr(node, part)
        first, maximum, other = node.first.rate, node.first.max, node.subsequent
        return MainHomeChargeSchedule(
            period=int(period),
            first_buyer_thresholds=tuple(first.thresholds),
            first_buyer_rates=tuple(first.rates),
            first_buyer_maximum=float(maximum),
            other_buyer_thresholds=tuple(other.thresholds),
            other_buyer_rates=tuple(other.rates),
        )
    except AttributeError as error:
        raise ValueError(
            f"The engine has no main-home SDLT schedule at {ENGINE_SCHEDULE_PATH!r}."
        ) from error
