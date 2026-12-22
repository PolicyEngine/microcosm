"""Household gross income on the survey concept, from the engine's HBAI income.

The surveys whose income bands the UK stages match recipients to (LCFS p344p,
NEED's modelled gross household income, the NTS household income band) band
households on gross cash income: earnings, self-employment, investment and
pension income and cash benefits, before income tax, National Insurance,
council tax and pension contributions. policyengine-uk's
``household_gross_income`` is not that concept: it adds capital gains and the
imputed value of NHS, education and transport spending that its
``household_benefits`` counts (microcosm#1164). The engine's HBAI net income
with the deductions it takes to reach it added back is.

The ETB's disposable income (``disinc``) is that gross income less the direct
taxes: income tax, employees' National Insurance and council tax or Northern
Ireland domestic rates (``etb_disposable_income``). The engine's
``household_net_income`` is not that concept either: it also takes off the
indirect taxes and keeps the in-kind spending.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from microcosm.frame import Frame

#: The deductions policyengine-uk takes from HBAI income to reach
#: ``hbai_household_net_income`` (its ``HBAI_HOUSEHOLD_NET_INCOME_SUBTRACTS``),
#: less the ones the gross income does not add back; an engine-lane test fails
#: if the two lists together part from the engine's.
#: ``isa_cash_interest_flat_rate_charge`` (policyengine-uk 2.162.2) is a tax on
#: the cash interest in non-cash ISAs, like income tax; it is zero before
#: 2027-28.
UK_HBAI_GROSS_INCOME_DEDUCTIONS = (
    "council_tax",
    "domestic_rates",
    "income_tax",
    "isa_cash_interest_flat_rate_charge",
    "national_insurance",
    "student_loan_repayments",
    "employee_pension_contributions",
    "personal_pension_contributions",
    "maintenance_expenses",
    "external_child_payments",
    "LVT",
)
#: The engine's HBAI subtractions the gross income leaves subtracted.
#: ``trading_loss`` (policyengine-uk 2.131.0) is the year's self-employment
#: loss: the surveys' gross incomes count self-employment income net of losses,
#: so adding it back would band a loss-making household on its income before
#: the loss.
UK_HBAI_NET_INCOME_SUBTRACTS_NOT_ADDED_BACK = ("trading_loss",)
#: The engine variable the build reads for a household's HBAI net income: the
#: figure before negative incomes are reset to zero (policyengine-uk 2.132.4,
#: pe-uk#2402). The surveys' incomes the stages match recipients to are not
#: reset, and net income plus the deductions is gross income only before the
#: reset.
UK_HBAI_NET_INCOME_VARIABLE = "hbai_household_net_income_before_reset_to_zero"
#: The predictor name the stages and their donors give that income.
UK_HBAI_NET_INCOME_PREDICTOR = "hbai_household_net_income"
#: The engine variables a stage materializes to build the gross income.
UK_HBAI_GROSS_INCOME_VARIABLES = (
    UK_HBAI_NET_INCOME_VARIABLE,
    *UK_HBAI_GROSS_INCOME_DEDUCTIONS,
)
#: The direct taxes the ETB takes from gross income for disposable income.
UK_ETB_DIRECT_TAXES = (
    "income_tax",
    "national_insurance",
    "council_tax",
    "domestic_rates",
)


def household_level(
    frame: Frame, engine: object, variable: str, values: Any
) -> np.ndarray:
    """One materialized engine variable at household grain, persons summed."""

    household = frame.table("household")
    person = frame.table("person")
    declared = str(engine.variable_metadata(variable).entity)
    array = np.asarray(values)
    if declared == "household":
        return array.astype(float)
    if declared == "person":
        summed = (
            pd.Series(array.astype(float))
            .groupby(person["person_household_id"].to_numpy())
            .sum()
        )
        return summed.reindex(household["household_id"]).fillna(0.0).to_numpy()
    raise ValueError(f"unsupported entity {declared!r} for {variable}.")


def hbai_gross_income(frame: Frame, engine: object, materialized: Any) -> np.ndarray:
    """Household gross income: HBAI net income plus the engine's HBAI deductions.

    ``materialized`` holds every ``UK_HBAI_GROSS_INCOME_VARIABLES`` entry.
    """

    return sum(
        household_level(frame, engine, variable, materialized[variable])
        for variable in UK_HBAI_GROSS_INCOME_VARIABLES
    )


def etb_disposable_income(
    frame: Frame, engine: object, materialized: Any
) -> np.ndarray:
    """Household disposable income on the ETB's concept (``disinc``).

    Gross cash income (``hbai_gross_income``) less income tax, employees'
    National Insurance and council tax or domestic rates. ``materialized``
    holds every ``UK_HBAI_GROSS_INCOME_VARIABLES`` entry, the direct taxes
    among them.
    """

    gross = hbai_gross_income(frame, engine, materialized)
    return gross - sum(
        household_level(frame, engine, variable, materialized[variable])
        for variable in UK_ETB_DIRECT_TAXES
    )


def income_tenths(
    income: Sequence[float], equivalisation: Sequence[float], weights: Sequence[float]
) -> np.ndarray:
    """Each household's weighted tenth of equivalised income, 1 (lowest) to 10.

    The LCFS consumption stage's decile fit and the TV licence receipt rank
    households by it (microcosm#2040).
    """

    scale = np.asarray(equivalisation, dtype=float)
    if not bool(np.all(scale > 0)):
        raise ValueError("Every household needs a positive equivalence scale.")
    equivalised = np.asarray(income, dtype=float) / scale
    weight = np.asarray(weights, dtype=float)
    order = np.argsort(equivalised, kind="stable")
    cumulative = np.cumsum(weight[order]) / weight.sum()
    cuts = equivalised[order][
        np.minimum(
            np.searchsorted(cumulative, np.arange(1, 10) / 10.0, side="left"),
            len(order) - 1,
        )
    ]
    return np.searchsorted(cuts, equivalised, side="left") + 1
