"""The backcast's engine comparator against the installed policyengine-us.

The comparator must grow weights by the engine's own population parameter,
which is not the Census estimate the scorecard scores against, and must
refuse Social Security growth read across the engine's 2023 to 2024 basis
break.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from microcosm.build.us_runtime import static_aging_backcast as us
from microcosm.calibrate.backcast import BackcastInputError, _log_growth, _same_growth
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


def test_engine_social_security_holds_soi_benefits_before_the_break(
    system, monkeypatch
) -> None:
    """The installed engine is in ENGINE_OUTTURNS, which says its Social
    Security total holds SOI Table 1.4's own benefits through tax year 2023.
    The total takes that series' id and stops being a projection. It is not
    SSA's payments, so a method grown by it does not fit the payments row.
    From 2024 the total keeps the engine's id."""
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
        us.SOI_SOCIAL_SECURITY_SERIES
    }
    payments = us.us_actuals(years).get("ssa_oasdi_benefit_payments", 2023)
    assert payments.series == us.SSA_PAYMENTS_SERIES
    assert not social_security & named.projected_inputs
    assert social_security <= chosen.projected_inputs
    assert "policyengine-us " in named.source

    later = us._engine_series(_frame(), YEARS)
    assert us.engine_outturn_identities(later, us.us_actuals(YEARS), YEARS) == later


def test_engine_outturns_registry_matches_the_installed_parameters(system) -> None:
    """Every ENGINE_OUTTURNS entry for the installed engine, checked against
    its parameter file and, where captured, the publication. A new engine
    version fails here until someone reads its files and adds an entry."""
    from policyengine_core.parameters.operations.get_parameter import get_parameter

    version = us._engine_version()
    assert version in us.ENGINE_OUTTURNS, (
        f"policyengine-us {version} has no ENGINE_OUTTURNS entry; read its "
        "parameter files and add one"
    )
    entries = us.ENGINE_OUTTURNS[version]
    by_parameter = {entry.parameter: entry for entry in entries}
    payments = us.ssa_benefit_payments(us.read_capture(us.SSA_BENEFIT_PAYMENTS_CAPTURE))

    def value(path: str, year: int) -> float:
        return float(get_parameter(system.parameters, path)(f"{year}-01-01"))

    # CBO's Social Security parameter is SSA Table 4.A3 calendar-year
    # payments (millions in the capture) every year of its span, and not the
    # year after.
    cbo = "calibration.gov.cbo.social_security"
    held = by_parameter[cbo]
    assert held.series == us.SSA_PAYMENTS_SERIES
    for year in range(held.first_year, held.last_year + 1):
        assert value(cbo, year) == 1e6 * payments[year], year
    after = held.last_year + 1
    assert value(cbo, after) != 1e6 * payments[after]

    # The SOI parameters hold their own Table 1.4 values, one per tax year of
    # the span, each cited to that year's table. From tax year 2022 the table
    # labels its wage column "total wages, total" (Form 1040 line 1z). The
    # authored years are the file's own keys: policyengine-core extends a
    # parameter with uprating metadata to 2100 at load, so the runtime
    # values_list holds projections too. policyengine-us's
    # get_parameter_last_year reads the file for the same reason.
    for path, measure, series in (
        (
            "calibration.gov.irs.soi.social_security",
            lambda year: "social security benefits, total",
            us.SOI_SOCIAL_SECURITY_SERIES,
        ),
        (
            "calibration.gov.irs.soi.employment_income",
            lambda year: "salaries and wages" if year < 2022 else "total wages, total",
            us.SOI_WAGES_SERIES,
        ),
    ):
        (entry,) = [e for e in entries if e.parameter == path and e.series == series]
        parameter = get_parameter(system.parameters, path)
        authored = yaml.safe_load(Path(parameter.file_path).read_text())["values"]
        explicit = sorted(int(str(key)[:4]) for key in authored)
        assert explicit == list(range(entry.first_year, entry.last_year + 1))
        titles = [reference["title"] for reference in parameter.metadata["reference"]]
        for year in explicit:
            assert any(
                f"Table 1.4, tax year {year}, {measure(year)}" in title
                for title in titles
            ), year

    # An entry that declares the columns its series measures names engine
    # variables that follow its parameter, so those columns follow the total
    # the entry renames. They are resolved as the engine series are
    # (uprating_series: the dataset's override first, as the engine extends
    # a dataset, then a per-capita path to the total it derives from), since
    # per-capita uprating rewrites the uprating path of each input variable
    # that follows a national total to ``<total>_per_capita`` when the system
    # loads.
    from microcosm.frame.adapters.policyengine_us import uprating_series

    declared = [entry for entry in entries if entry.columns]
    assert {entry.parameter for entry in declared} == {
        "calibration.gov.irs.soi.social_security",
        "calibration.gov.irs.soi.employment_income",
    }
    for entry in declared:
        _, _, mapping = uprating_series(
            entry.columns, (entry.first_year,), system=system
        )
        assert {
            column: mapping.get(column) for column in entry.columns
        } == dict.fromkeys(entry.columns, entry.parameter), entry

    # After its last SOI year, the SOI Social Security total grows by the CBO
    # parameter. That year is also the CBO parameter's last year of SSA
    # payments, so the extension never grows as those payments and the
    # registry has one entry for this total. Over its last two years SOI's
    # own total grows otherwise than the payments do.
    soi = "calibration.gov.irs.soi.social_security"
    (own,) = [e for e in entries if e.parameter == soi]
    assert own.series == us.SOI_SOCIAL_SECURITY_SERIES
    assert get_parameter(system.parameters, soi).metadata["uprating"] == cbo
    assert own.last_year == held.last_year
    assert not _same_growth(
        _log_growth(value(soi, 2022), value(soi, 2023)),
        _log_growth(payments[2022], payments[2023]),
    )
    assert _same_growth(
        _log_growth(value(soi, after - 1), value(soi, after)),
        _log_growth(value(cbo, after - 1), value(cbo, after)),
    )
