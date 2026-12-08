"""The backcast's engine comparator against the installed policyengine-us.

The comparator must grow weights by the engine's own population parameter,
which is not the Census estimate the scorecard scores against, and must
refuse Social Security growth read across the engine's 2023 to 2024 basis
break.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import static_aging_backcast as us
from microcosm.calibrate.backcast import BackcastInputError
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

YEARS = (2024, 2025)


@pytest.fixture(scope="module")
def system():
    from policyengine_us import CountryTaxBenefitSystem

    return CountryTaxBenefitSystem()


def test_engine_population_is_the_engine_parameter_not_census(system) -> None:
    from policyengine_core.parameters.operations.get_parameter import get_parameter

    totals, _, mapping, (path, population) = us._engine_parameters(
        [*us.SOCIAL_SECURITY_COLUMNS, "household_weight"], YEARS, system=system
    )
    assert path == "calibration.gov.census.populations.total"
    parameter = get_parameter(system.parameters, path)
    assert population == {year: float(parameter(f"{year}-01-01")) for year in YEARS}
    # The weight series is the population, never a column's series.
    assert "household_weight" not in mapping
    for column in us.SOCIAL_SECURITY_COLUMNS:
        assert mapping[column] in totals
    census = us.census_population_totals(
        us.census_population(us.read_capture(us.CENSUS_CAPTURE))
    )
    engine_growth = population[2025] / population[2024]
    census_growth = census[2025] / census[2024]
    assert engine_growth != pytest.approx(census_growth, abs=1e-4)


def _frame() -> Frame:
    ids = np.arange(3, dtype="int64")
    tables = {
        entity: pd.DataFrame({US_SCHEMA.entity_id_column(entity): ids})
        for entity in US_SCHEMA.entities
    }
    for group in US_SCHEMA.group_entities:
        tables["person"][US_SCHEMA.membership_column(group)] = ids
    tables["person"]["age"] = [30, 70, 90]
    tables["person"]["is_female"] = [False, True, True]
    for column in us.SOCIAL_SECURITY_COLUMNS:
        tables["person"][column] = [0.0, 20_000.0, 0.0]
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.ones(3), WeightKind.CALIBRATED)},
        metadata={"time_period": 2023},
    )


def test_engine_series_refuse_the_social_security_break(system, monkeypatch) -> None:
    engine_parameters = us._engine_parameters
    monkeypatch.setattr(
        us,
        "_engine_parameters",
        lambda columns, years: engine_parameters(columns, years, system=system),
    )
    with pytest.raises(BackcastInputError, match="change basis between 2023 and 2024"):
        us._engine_series(_frame(), (2023, 2024))
    chosen = us._engine_series(_frame(), YEARS)
    assert chosen.population_series == (
        us.ENGINE_SERIES_PREFIX + "calibration.gov.census.populations.total"
    )
    assert set(chosen.series_ids.values()) == {
        us.ENGINE_SERIES_PREFIX + name for name in chosen.series.totals
    }


def test_engine_social_security_holds_ssa_payments_before_the_break(
    system, monkeypatch
) -> None:
    """The installed engine is in ENGINE_OUTTURNS, which says its Social
    Security totals grow as SSA Table 4.A3 calendar-year payments within 2021
    to 2023. The captured payments corroborate it, so the totals take the
    payments' series id and stop being projections. From 2024 they keep the
    engine's id."""
    engine_parameters = us._engine_parameters
    monkeypatch.setattr(
        us,
        "_engine_parameters",
        lambda columns, years: engine_parameters(columns, years, system=system),
    )
    years = (2022, 2023)
    chosen = us._engine_series(_frame(), years)
    named = us.engine_outturn_identities(chosen, us.us_actuals(years), years)
    social_security = {chosen.column_series[c] for c in us.SOCIAL_SECURITY_COLUMNS}
    assert {named.series_ids[name] for name in social_security} == {
        us.SSA_PAYMENTS_SERIES
    }
    assert not social_security & named.projected_inputs
    assert social_security <= chosen.projected_inputs
    assert "policyengine-us " in named.source

    later = us._engine_series(_frame(), YEARS)
    assert us.engine_outturn_identities(later, us.us_actuals(YEARS), YEARS) == later
