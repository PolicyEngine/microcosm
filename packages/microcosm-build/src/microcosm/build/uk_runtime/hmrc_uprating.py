"""Declared uprating of HMRC SPI band rows to the UK calibration year.

The SPI income-by-band facts (Tables 3.6 and 3.7, tax year 2023-24) are the
only published distribution of taxable income by component, and the
calibration binds them at period 2025. Bound as published they hold 2023-24
nominal levels against a spine the engine has already uprated to 2025, which
the v20 national build measured as a 13 percent income-tax shortfall and
state-pension bands 8 to 18 percent over (PolicyEngine/chronicle#280 lane, assessment of
2026-09-21). Every reference in the family now declares an ``uprating_index``
and one of the two appliers below transports its value:

* amount rows: the ratio of a policyengine-uk parameter between the fact's
  opening-year instant and the calibration year's, the same calendar-year
  instants the SPI donor rebasing uses (``spi_income._spi_income_uprating_factors``).
  Savings interest takes two legs, since the index of its history is not the
  one policyengine-uk's dataset projection applies: ONS household interest
  income to the frame's survey year, then GDP per head to the calibration year
  (``UK_SPI_SAVINGS_INTEREST_INDEX_CONCEPT``). The Table 3.7 interest and
  other income rows grow by the OBR's forecast of savings income instead
  (``UK_OBR_SAVINGS_INCOME_GROWTH_INDEX_CONCEPT``, microcosm#1418).
  The OBR indices are calendar-year series keyed at 1 January, so the engine's
  period 2025 is calendar 2025 for incomes; the state pension rate is the
  tax-year rate the engine pays for the whole year, so its rows move by that
  rate's ratio;
* count rows: HMRC's own projection of taxpayer numbers by total-income band
  (Income Tax liabilities statistics, Table 2.5), as the calendar-year window
  of the two overlapping tax years over the fact's year, read from the
  vendored ``hmrc_itl_taxpayer_counts.json`` resource so the factor is
  refused when the resource lags the feed pin. The State Pension rows move
  by HMRC's projection of their own population instead, Income Tax payers of
  State Pension age (Tables 2.1 and 2.2), read from the same resource.

María's ruling of 2026-09-22: the calibration binds at calendar 2025; facts
published by fiscal or tax year use the months to the end of that year.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import importlib.util
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import cache, partial
from importlib.resources import files
from pathlib import Path
from typing import Any

from microcosm.build.ledger_targets import (
    CALENDAR_YEAR_WINDOW_WEIGHTS,
    MONTHLY_WINDOW_COUNT_X_MEAN,
    LedgerTargetReference,
    TargetRegistry,
)
from microcosm.build.uk_runtime.frs_release import resolve_uk_year_rule
from microcosm.build.uk_runtime.ledger_fact_vendoring import vendored_rows
from microcosm.calibrate.geography_constants import UK_REGION_TIER

UK_ENGINE_PARAMETER_INDEX_PREFIX = "policyengine_uk_parameter:"
UK_ENGINE_INDEX_BASIS = (
    "policyengine-uk parameter ratio between 1 January of the fact's opening "
    "year and 1 January of the calibration year (the SPI donor rebasing convention)"
)
#: The month DWP's annual uprating takes effect. The engine keys a tax-year
#: rate at 1 January of the year it opens (policyengine-uk moves the April
#: values to 1 January), so a month from April on is paid at that year's rate
#: and January to March at the previous year's.
UK_BENEFIT_UPRATING_MONTH = 4
UK_ENGINE_MONTHLY_INDEX_BASIS = (
    "policyengine-uk parameter ratio between 1 January of the year whose rate "
    "is paid in each window month (from April, that year; before, the previous "
    "year) and 1 January of the calibration year, per month"
)
UK_MONTHLY_UPRATING_ADJUDICATION = (
    "microcosm#1069 R1 (María, 2026-09-30): the State Pension level binds the "
    "calendar-2025 Stat-Xplore points, each put on the engine's 2025 rate "
    "basis, so only the February point (paid at the 2024-25 rate) moves"
)

#: The parameter paths a UK reference may name behind the prefix. One per SPI
#: income component the family binds, each the index the engine itself uprates
#: that variable with, plus the new State Pension weekly rate for the state
#: pension rows (the engine pays the tax-year rate for the whole period), and
#: the employer Class 1 rate for the employer NICs relief on salary sacrifice
#: (HMRC's 2024-25 relief at 13.8% restated to the rate the engine charges in
#: the calibration year, microcosm#1069 c11).
UK_ENGINE_INDEX_PARAMETERS: tuple[str, ...] = (
    "gov.economic_assumptions.indices.obr.average_earnings",
    "gov.economic_assumptions.indices.obr.per_capita.mixed_income",
    "gov.economic_assumptions.indices.obr.per_capita.gdp",
    "gov.economic_assumptions.indices.obr.private_pension_index",
    "gov.economic_assumptions.indices.ons.household_interest_income",
    "gov.dwp.state_pension.new_state_pension.amount",
    "gov.hmrc.national_insurance.class_1.rates.employer",
)
UK_ENGINE_INDEX_CONCEPTS: tuple[str, ...] = tuple(
    f"{UK_ENGINE_PARAMETER_INDEX_PREFIX}{path}" for path in UK_ENGINE_INDEX_PARAMETERS
)

UK_HMRC_TAXPAYER_GROWTH_INDEX_CONCEPT = (
    "hmrc.itl_2026.taxpayer_count_growth_by_total_income_band"
)
UK_HMRC_TOTAL_INCOME_GROWTH_INDEX_CONCEPT = (
    "hmrc.itl_2026.total_income_growth_by_total_income_band"
)
UK_HMRC_TOTAL_TAX_GROWTH_INDEX_CONCEPT = (
    "hmrc.itl_2026.total_tax_growth_by_total_income_band"
)
UK_HMRC_TAXPAYER_COUNTS_RESOURCE = "hmrc_itl_taxpayer_counts.json"
UK_HMRC_TAXPAYER_COUNT_CONCEPT = "hmrc.spi_taxpayer_count"
UK_HMRC_TAXPAYER_COUNT_MEASURE_ID = "total_taxpayer_count"
#: Table 2.5 growth indices: the vendored resource carries the three Table 2.5
#: measures for every band and year, and each index concept reads one of them.
UK_HMRC_ITL_GROWTH_MEASURES: Mapping[str, tuple[str, str]] = {
    UK_HMRC_TAXPAYER_GROWTH_INDEX_CONCEPT: (
        "hmrc.spi_taxpayer_count",
        "total_taxpayer_count",
    ),
    UK_HMRC_TOTAL_INCOME_GROWTH_INDEX_CONCEPT: (
        "hmrc.spi_total_income_before_tax_amount",
        "total_income_amount",
    ),
    UK_HMRC_TOTAL_TAX_GROWTH_INDEX_CONCEPT: (
        "hmrc.spi_total_tax_amount",
        "total_tax_amount",
    ),
}
UK_HMRC_ITL_GROWTH_BASIS = (
    "HMRC Income Tax liabilities statistics Table 2.5 {measure} by total-income "
    "band: the calendar-year window of the two tax years overlapping the "
    "calibration year over the SPI fact's year, summed over the Table 2.5 bands "
    "the SPI band spans"
)
#: The same Table 2.5 growth over all income ranges, for a row with no income
#: band: the SPI income-by-area cells (Tables 3.14 and 3.15) are every
#: taxpayer's employment or self-employment income in an area, so they move by
#: HMRC's projected growth of all taxpayers and their total income, the index
#: family the national band rows already use (microcosm#1123).
UK_HMRC_TAXPAYER_GROWTH_ALL_BANDS_INDEX_CONCEPT = (
    "hmrc.itl_2026.taxpayer_count_growth_all_bands"
)
UK_HMRC_TOTAL_INCOME_GROWTH_ALL_BANDS_INDEX_CONCEPT = (
    "hmrc.itl_2026.total_income_growth_all_bands"
)
UK_HMRC_ITL_ALL_BAND_GROWTH_MEASURES: Mapping[str, tuple[str, str]] = {
    UK_HMRC_TAXPAYER_GROWTH_ALL_BANDS_INDEX_CONCEPT: (
        "hmrc.spi_taxpayer_count",
        "total_taxpayer_count",
    ),
    UK_HMRC_TOTAL_INCOME_GROWTH_ALL_BANDS_INDEX_CONCEPT: (
        "hmrc.spi_total_income_before_tax_amount",
        "total_income_amount",
    ),
}
#: SPI Table 3.10's self-employment amounts by self-employment band
#: (microcosm#1418): a band's amount is its count times its mean, so it moves
#: by the count rows' all-ranges taxpayer growth times the OBR's mixed income
#: per head, the index policyengine-uk grows self-employment income by. Each
#: band's mean then moves as the engine moves incomes, where growing the two
#: rows on unrelated indices would make calibration tilt the band (the
#: independent review of microcosm#1420, finding 2).
UK_SPI_SELF_EMPLOYMENT_BAND_AMOUNT_INDEX_CONCEPT = (
    "hmrc.itl_2026.taxpayer_count_growth_all_bands_times_obr_per_capita_mixed_income"
)
UK_SPI_SELF_EMPLOYMENT_PROFIT_PARAMETER = (
    "gov.economic_assumptions.indices.obr.per_capita.mixed_income"
)
UK_HMRC_ITL_ALL_BAND_GROWTH_BASIS = (
    "HMRC Income Tax liabilities statistics Table 2.5 {measure} over all income "
    "ranges: the calendar-year window of the two tax years overlapping the "
    "calibration year over the SPI fact's year"
)
#: The SPI State Pension amount by band (microcosm#1069): an amount row is the
#: band's recipients times the amount each is paid, so it moves by the growth
#: its count row declares times the rate the engine pays. Moving it by the rate
#: alone held the band's recipients at the fact year's number while the count
#: row grew them, and the two rows described different populations.
UK_SPI_STATE_PENSION_RATE_PARAMETER = "gov.dwp.state_pension.new_state_pension.amount"
#: The SPI State Pension rows by band, moved by their own population
#: (microcosm#1069). A band's growth in all its taxpayers (Table 2.5) need not
#: be its State Pension recipients' growth: summed over the bands it moved the
#: count rows 4.8% from 2023-24 to calendar 2025, while HMRC projects Income
#: Tax payers of State Pension age 10.4% higher (Table 2.1), and HMRC projects
#: no age group by band. So every band moves by one factor, the growth of the
#: bound State Pension age level, and the rows hold their 2023-24 shares of it.
#:
#: That gives up, for these rows, the movement between bands that the Table
#: 2.5 appliers above keep for the other SPI rows (microcosm#1063): Table 2.5's
#: band growth is all taxpayers', mostly workers', and nothing published says
#: how pensioners move between bands. Holding the shares is the near-term
#: choice on microcosm#1069 (the level is HMRC's, the shape a 2023-24
#: snapshot) until each band fact is bound at its own year. The alternative,
#: Table 2.5's band factors raked to the same level, would set the GBP
#: 15,000-20,000 band 6.6% lower and the GBP 100,000-150,000 band 18.7% higher
#: (docs/evidence/uk-pensioner-taxpayers-1069).
#:
#: The level is the twelve region-tier areas of Table 2.2, the residents the
#: frame holds and the ``hmrc.itl.state_pension_age_taxpayers`` rows bind. The
#: 2023-24 SPI rows count every UK taxpayer, including those HMRC allocates to
#: no region: SPI 2023-24's note 4 to Table 3.11 puts some members of the
#: Forces and Merchant Navy, a small number of people serving overseas or with
#: overseas addresses, and a small number whose postcode could not be
#: identified "in the UK figures", so its four nations
#: hold 36.401m taxpayers against the United Kingdom's 36.7m. Table 3.6 counts
#: that United Kingdom universe: its all-ranges employment count is Table
#: 3.11's United Kingdom 27.3m, against 27.189m over the four nations. ITL's
#: 2023-24 columns restate the SPI (Table 2.1's United Kingdom 36.7m, Table
#: 2.2's four nations 36.401m), so Table 2.1's United Kingdom count at State
#: Pension age is the SPI rows' universe and Table 2.2's areas are the
#: residents (0.16m apart in calendar 2025, 1.8%). The factor therefore
#: divides the resident window by Table 2.1's 2023-24 count and is United
#: Kingdom growth times the resident share; both are receipted, and a year
#: whose areas exceed its United Kingdom count is refused. The resident share
#: of State Pension recipients is taken to be that of all taxpayers of State
#: Pension age.
UK_HMRC_STATE_PENSION_AGE_GROWTH_INDEX_CONCEPT = (
    "hmrc.itl_2026.resident_state_pension_age_taxpayer_growth"
)
UK_SPI_STATE_PENSION_AGE_AMOUNT_INDEX_CONCEPT = (
    "hmrc.itl_2026.resident_state_pension_age_taxpayer_growth"
    "_times_new_state_pension_rate"
)
UK_HMRC_STATE_PENSION_AGE_MEASURE_ID = "state_pension_age"
UK_HMRC_ITL_UK_GEOGRAPHY_ID = "K02000001"
UK_HMRC_STATE_PENSION_AGE_GROWTH_BASIS = (
    "HMRC Income Tax liabilities statistics, Income Tax payers of State Pension "
    "age: the calendar-year window of the two tax years overlapping the "
    "calibration year, summed over the twelve region-tier areas of Table 2.2 "
    "(residents), over Table 2.1's United Kingdom count in the SPI fact's year "
    "(every UK taxpayer, as the SPI rows count); the same factor for every band, "
    "United Kingdom growth times the resident share"
)
#: The SPI savings interest amount by band (microcosm#1095, uk-data#541).
#: policyengine-uk's dataset projection grew ``savings_interest_income`` by
#: GDP per head, but the variable's own index, ONS household interest income,
#: is what records its history: x1.99 from 2022 to 2023 as rates rose, against
#: GDP per head's x1.05. The frame holds survey-year values (the SPI donors are
#: rebased to that year by the history index) and the engine projects them to
#: the calibration year. So a fact moves to the survey year by the history
#: index and from there by the projection's, the path the data takes. No SPI
#: target follows this concept since microcosm#1418, and from policyengine-uk
#: 2.165.2 the engine projects savings interest by the OBR's savings income per
#: person in 2022 to 2025 under the rule the producer declares, so its GDP per
#: head leg is the projection only of a dataset that declares no rule.
UK_SPI_SAVINGS_INTEREST_INDEX_CONCEPT = (
    "policyengine_uk.household_interest_income_to_dataset_year_then_per_capita_gdp"
)
UK_SPI_SAVINGS_INTEREST_HISTORY_PARAMETER = (
    "gov.economic_assumptions.indices.ons.household_interest_income"
)
UK_SPI_SAVINGS_INTEREST_PROJECTION_PARAMETER = (
    "gov.economic_assumptions.indices.obr.per_capita.gdp"
)
#: The SPI Table 3.7 interest and other income rows by band (María's ruling of
#: 2026-10-29, microcosm#1418): the OBR's forecast growth of savings income,
#: the path the Budget's savings costing grows its base by. The engine's own
#: index (GDP per head, ``UK_SPI_SAVINGS_INTEREST_INDEX_CONCEPT``) grew the
#: interest rows x1.192 to calendar 2025, where HMRC's tax on savings grows
#: x1.52 and the OBR's savings income x1.36, so the calibration met the
#: savings tax rows through the one savings column nothing bound
#: (microcosm#1419). The row is the savings income line of the October 2026
#: EFO's receipts Table 4.5, "Self-employed income streams: growth rates":
#: growth on a year earlier, pre-measures, from 2024-25.
UK_OBR_SAVINGS_INCOME_GROWTH_INDEX_CONCEPT = "obr.efo_2026_10.savings_income_growth"
UK_OBR_SAVINGS_INCOME_GROWTH_RESOURCE = "obr_savings_income_growth_facts.json"
UK_OBR_SAVINGS_INCOME_GROWTH_CONCEPT = "obr.self_employed_income_growth.savings_income"
UK_OBR_SAVINGS_INCOME_GROWTH_MEASURE = "growth_rate"
UK_OBR_SAVINGS_INCOME_GROWTH_BASIS = (
    "OBR Economic and fiscal outlook, October 2026, receipts Table 4.5, the "
    "savings income row's growth on a year earlier, chained from the SPI "
    "fact's year to each fiscal year of the calendar-year window and weighted "
    "by the months each contributes"
)
UK_OBR_SAVINGS_INCOME_GROWTH_ADJUDICATION = (
    "María's ruling of 2026-10-29 (microcosm#1418): the Table 3.7 interest and "
    "other income rows follow the OBR's savings income forecast, with the "
    "engine's interest projection revisited when PolicyEngine/policyengine-uk#2638 "
    "lands"
)
UK_DATASET_YEAR_RULE = "survey_year"
UK_HISTORY_THEN_PROJECTION_BASIS = (
    "policyengine-uk parameter ratios in two legs: {history} between 1 January of "
    "the fact's opening year and 1 January of the dataset's year, the index of "
    "the variable's history, then {projection} from there to 1 January of the "
    "calibration year, the index the engine's dataset projection applies"
)
UK_RECIPIENT_AMOUNT_GROWTH_BASIS = (
    "recipients times the amount per recipient: the band's recipients grow by the "
    "count row's index ({count_basis}) and the amount per recipient by "
    "the pinned engine's {parameter} between 1 January of the fact's opening year and "
    "1 January of the calibration year"
)
UK_INCOME_UPRATING_ADJUDICATION = (
    "PolicyEngine/chronicle#280 lane (María, 2026-09-22): the calibration binds at calendar "
    "2025; facts published by fiscal or tax year use the months to the end of "
    "that year; policy amounts move by the rate the engine pays at the period"
)

#: SPI Table 3.6/3.7 band lower edge -> the Table 2.5 bands (lower, upper) it
#: sits in. Table 2.5 merges 30-40k with 40-50k, 50-70k with 70-100k and
#: 200-300k with 300-500k, and splits 1m+ into 1m-2m and 2m+ (the SPI band
#: takes both). Upper edges are the publisher's; None is open-ended.
SPI_BAND_TO_ITL_BANDS: Mapping[int, tuple[tuple[int, int | None], ...]] = {
    12_570: ((12_570, 15_000),),
    15_000: ((15_000, 20_000),),
    20_000: ((20_000, 30_000),),
    30_000: ((30_000, 50_000),),
    40_000: ((30_000, 50_000),),
    50_000: ((50_000, 100_000),),
    70_000: ((50_000, 100_000),),
    100_000: ((100_000, 150_000),),
    150_000: ((150_000, 200_000),),
    200_000: ((200_000, 500_000),),
    300_000: ((200_000, 500_000),),
    500_000: ((500_000, 1_000_000),),
    1_000_000: ((1_000_000, 2_000_000), (2_000_000, None)),
}
#: Every Table 2.5 band edge, for a band the lower-edge table does not carry
#: (the regional Table 3.11 top band is 200,000 and over).
ITL_BANDS: tuple[tuple[int, int | None], ...] = (
    (12_570, 15_000),
    (15_000, 20_000),
    (20_000, 30_000),
    (30_000, 50_000),
    (50_000, 100_000),
    (100_000, 150_000),
    (150_000, 200_000),
    (200_000, 500_000),
    (500_000, 1_000_000),
    (1_000_000, 2_000_000),
    (2_000_000, None),
)


def itl_bands_spanned(
    lower: int, upper: int | None, *, open_top: bool = False
) -> tuple[tuple[int, int | None], ...]:
    """The Table 2.5 bands an SPI band spans, refused on a mismatch.

    A band spelled by its lower edge alone is an SPI Table 3.6/3.7 band and
    takes the declared table; ``open_top`` is a publisher's "and over" band
    and takes every Table 2.5 band from its lower edge up.
    """

    if open_top:
        spanned = tuple(band for band in ITL_BANDS if band[0] >= lower)
        if not spanned or spanned[0][0] != lower:
            raise ValueError(f"no Table 2.5 band opens at {lower}.")
        return spanned
    declared = SPI_BAND_TO_ITL_BANDS.get(lower)
    if upper is None:
        if declared is None:
            raise ValueError(f"no declared Table 2.5 band for the SPI band at {lower}.")
        return declared
    if declared is not None and (declared[-1][1] is None or upper <= declared[-1][1]):
        # An SPI band spelled with both edges (Table 3.3, 3.11) sits inside the
        # Table 2.5 band its lower edge declares.
        return declared
    spanned = tuple(
        band
        for band in ITL_BANDS
        if band[0] >= lower and band[1] is not None and band[1] <= upper
    )
    if not spanned or spanned[0][0] != lower or spanned[-1][1] != upper:
        raise ValueError(f"the SPI band {lower}-{upper} does not tile Table 2.5 bands.")
    return spanned


ParameterValue = Callable[[str, str], float]
_LEDGER_FILTER_PREFIX = "ledger_filter_"
_ANNUAL_PERIOD_TYPES = frozenset(("tax_year", "fiscal_year"))


_UK_PACKAGE = "microcosm.build.uk"
#: The vendored engine values the compile reads instead of the engine: one
#: value per declared parameter per 1 January of ``UK_ENGINE_PIN_YEARS``,
#: written by ``UK_ENGINE_PINS_TOOL`` from the installed policyengine-uk and
#: held in lockstep with it by a ``requires_uk`` test. The compile itself
#: therefore runs, and reproduces, without the engine (the fast CI tiers
#: carry no country package).
UK_ENGINE_PINS_RESOURCE = "hmrc_uprating_engine_pins.json"
UK_ENGINE_PINS_TOOL = "tools/pin_uk_uprating_engine_values.py"
#: The 1 January instants the pins carry: every opening year an SPI or Table
#: 2.5 fact can have, and every calibration year the lane binds.
UK_ENGINE_PIN_YEARS: tuple[int, ...] = tuple(range(2019, 2027))


@cache
def _engine_system() -> Any:
    from policyengine_uk import CountryTaxBenefitSystem

    return CountryTaxBenefitSystem()


def installed_engine_version() -> str:
    """The policyengine-uk version the environment carries (``absent`` if none)."""

    try:
        return importlib.metadata.version("policyengine-uk")
    except importlib.metadata.PackageNotFoundError:
        return "absent"


@cache
def live_engine_parameter_value(path: str, instant: str) -> float:
    """The installed engine's value of ``path`` at ``instant`` (``YYYY-MM-DD``).

    Only the pin tool and its lockstep test read the engine; the compile reads
    the vendored pins. Cached per (path, instant): the engine materialises a
    whole parameter snapshot per instant, which is seconds of work.
    """

    node = _engine_system().parameters(instant)
    for part in path.split("."):
        node = getattr(node, part)
    return float(node)


@cache
def engine_parameter_pins() -> Mapping[str, Any]:
    """The vendored engine values (``UK_ENGINE_PINS_RESOURCE``), read once."""

    text = (
        files(_UK_PACKAGE).joinpath(UK_ENGINE_PINS_RESOURCE).read_text(encoding="utf-8")
    )
    payload = json.loads(text)
    engine = payload.get("engine") or {}
    if (
        payload.get("schema_version") != 1
        or engine.get("package") != "policyengine-uk"
        or not str(engine.get("version") or "").strip()
        or tuple(payload.get("values") or ()) != UK_ENGINE_INDEX_PARAMETERS
    ):
        raise ValueError(
            f"{UK_ENGINE_PINS_RESOURCE} does not carry schema 1 policyengine-uk pins "
            f"for exactly {list(UK_ENGINE_INDEX_PARAMETERS)}; re-run "
            f"{UK_ENGINE_PINS_TOOL} with the uk extra installed."
        )
    return payload


def engine_parameter_value(path: str, instant: str) -> float:
    """The pinned engine's value of ``path`` at ``instant``, from the vendored pins."""

    try:
        value = float(engine_parameter_pins()["values"][path][instant])
    except KeyError:
        raise ValueError(
            f"policyengine-uk parameter {path!r} at {instant} is not in the "
            f"vendored engine pins ({UK_ENGINE_PINS_RESOURCE}); re-run "
            f"{UK_ENGINE_PINS_TOOL} with the uk extra installed."
        ) from None
    if not value > 0:
        raise ValueError(
            f"policyengine-uk parameter {path!r} is {value!r} at {instant}; an "
            "uprating index must be positive."
        )
    return value


def _engine_version() -> str:
    return str(engine_parameter_pins()["engine"]["version"])


def pinned_engine_version() -> str:
    """The policyengine-uk version the vendored engine pins were taken from."""

    return _engine_version()


_ENGINE_MODULE = "policyengine_uk"
_ENGINE_MODULE_FILE = "policyengine_uk/__init__.py"


def _engine_origin() -> str | None:
    """The file ``policyengine_uk`` imports from, or None if it does not import.

    A module object in ``sys.modules`` without a spec leaves nothing to check,
    so it is refused here, not by ``find_spec``'s ``ValueError``.
    """

    try:
        spec = importlib.util.find_spec(_ENGINE_MODULE)
    except ValueError as exc:
        raise RuntimeError(
            f"{_ENGINE_MODULE} is loaded without a module spec, so the UK build "
            "cannot check which policyengine-uk it imports."
        ) from exc
    return None if spec is None else spec.origin


def _engine_distribution_file() -> tuple[str, str | None] | None:
    """The policyengine-uk distribution's own ``__init__.py`` and its RECORD hash.

    None without a distribution; the hash is None where its RECORD carries no
    sha256 for the file.
    """

    try:
        distribution = importlib.metadata.distribution("policyengine-uk")
    except importlib.metadata.PackageNotFoundError:
        return None
    for path in distribution.files or ():
        if path.as_posix() == _ENGINE_MODULE_FILE:
            recorded = (
                path.hash.value
                if path.hash is not None and path.hash.mode == "sha256"
                else None
            )
            return str(distribution.locate_file(path)), recorded
    return str(distribution.locate_file(_ENGINE_MODULE_FILE)), None


def _record_sha256(path: str) -> str:
    """A file's sha256 as a wheel's RECORD writes it: urlsafe base64, unpadded."""

    digest = hashlib.sha256(Path(path).read_bytes()).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def assert_installed_engine_is_pinned() -> str:
    """Refuse a UK build on a policyengine-uk other than the pinned one.

    The release freezes its engine (María's ruling of 2026-10-16): uv.lock pins
    it for CI, but the UK extras accept any later release, so a build checks
    the engine it imports against the one its pins were taken from. The check
    runs at the start of ``full_build_cli.prepare_full_build`` and
    ``prepare_national_build``, before they read an input, again in
    ``spine_build._rules_engine``, which gives the spine build its engine, and
    at the start of the release-cut battery and of the certifier tool. The
    HMRC calibration helpers' default simulation factory, which no build path
    calls, checks too. The tools that regenerate committed surfaces (the
    coverage manifest, the H2 fixture, the reports) do not: CI's ``--check``
    jobs and the H2 parity run them on the lock.

    Three things must hold. The distribution's version is the pinned one,
    exactly, so a post-release or a local build of it (``2.180.0.post1``,
    ``2.180.0+local``) is refused. ``policyengine_uk`` imports from that
    distribution's own files, so a copy earlier on ``sys.path`` or an editable
    install is refused. And its ``__init__.py`` matches the distribution's
    RECORD, so a stale record beside other files is refused where the files
    differ there. An importable policyengine-uk without distribution metadata
    is refused, since its version cannot be read. An environment without
    policyengine-uk is left to the caller's own import.
    """

    installed = installed_engine_version()
    pinned = _engine_version()
    if installed not in ("absent", pinned):
        raise RuntimeError(
            f"policyengine-uk {installed} is installed, but the UK build is pinned "
            f"to {pinned} ({UK_ENGINE_PINS_RESOURCE}); sync the lock, or move the "
            f"lock and re-pin with {UK_ENGINE_PINS_TOOL} together."
        )
    origin = _engine_origin()
    if origin is None:
        return installed
    if installed == "absent":
        raise RuntimeError(
            "policyengine-uk imports but carries no distribution metadata, so "
            f"its version cannot be checked against the pinned {pinned} "
            f"({UK_ENGINE_PINS_RESOURCE}); install it from the lock."
        )
    own = _engine_distribution_file()
    if own is None or Path(origin).resolve() != Path(own[0]).resolve():
        raise RuntimeError(
            f"{_ENGINE_MODULE} imports from {origin}, not from the policyengine-uk "
            f"{installed} distribution's own files "
            f"({own[0] if own is not None else 'none found'}): a shadowing copy or "
            "an editable install; install it from the lock."
        )
    if own[1] is not None and _record_sha256(origin) != own[1]:
        raise RuntimeError(
            f"{origin} does not match the policyengine-uk {installed} "
            "distribution's RECORD, so its files are not the pinned release's; "
            "reinstall it from the lock."
        )
    return installed


def _opening_year(spec: Any, reference: LedgerTargetReference) -> int:
    period_type = str(spec.metadata.get("ledger_period_type") or "")
    if period_type not in _ANNUAL_PERIOD_TYPES:
        raise ValueError(
            f"UK target {spec.name!r}: uprating_index {reference.uprating_index!r} "
            f"transports fiscal- or tax-year facts; the resolved fact is a "
            f"{period_type or 'untyped'} period."
        )
    raw = str(spec.metadata.get("ledger_fact_period") or "")
    if not raw[:4].isdigit():
        raise ValueError(
            f"UK target {spec.name!r}: cannot read an opening year from the "
            f"resolved fact period {raw!r}."
        )
    return int(raw[:4])


def _target_year(reference: LedgerTargetReference) -> int:
    period = str(reference.period or "")
    if not period[:4].isdigit():
        raise ValueError(
            f"UK reference {reference.name!r}: a declared uprating needs a "
            "calendar-year target period."
        )
    return int(period[:4])


def _refuse_fact_after_target(spec: Any, opening_year: int, target_year: int) -> None:
    if opening_year > target_year:
        raise ValueError(
            f"UK target {spec.name!r}: the fact opens in {opening_year}, after the "
            f"calibration year {target_year}; a declared uprating never moves a "
            "value backwards."
        )


def _identity_aligned(
    spec: Any, reference: LedgerTargetReference, opening_year: int
) -> Any:
    """A fact that opens in the calibration year binds as published, receipted.

    A compile at the fact's own period (a tool or a test at an earlier target
    period) reads the declared index as an identity, so the row stays on the
    surface with its factor written rather than dropping out.
    """

    metadata = {
        **spec.metadata,
        "uprating_index": str(reference.uprating_index),
        "uprating_index_basis": "identity: the fact opens in the calibration year",
        "uprating_index_from_instant": f"{opening_year}-01-01",
        "uprating_index_to_instant": f"{opening_year}-01-01",
        "uprating_factor": "1",
        "ledger_value_before_alignment": f"{spec.value:.15g}",
        "uprating_adjudication": UK_INCOME_UPRATING_ADJUDICATION,
    }
    return replace(spec, metadata=metadata)


def align_hmrc_row_by_engine_index(
    reference: LedgerTargetReference,
    registry: TargetRegistry,
    *,
    parameter_path: str,
    parameter_value: ParameterValue = engine_parameter_value,
) -> TargetRegistry:
    """Move an amount row from its opening year to the calibration year.

    The factor is ``parameter(target-01-01) / parameter(opening-01-01)``; both
    values, the instants, the engine version and the pre-alignment value are
    written on the spec so the receipt reproduces without the engine.
    """

    expected = f"{UK_ENGINE_PARAMETER_INDEX_PREFIX}{parameter_path}"
    if reference.uprating_index != expected:
        return registry
    target_year = _target_year(reference)
    aligned = []
    for spec in registry.specs:
        if reference.value_operation == MONTHLY_WINDOW_COUNT_X_MEAN:
            aligned.append(
                _align_monthly_count_x_mean(
                    spec,
                    parameter_path=parameter_path,
                    parameter_value=parameter_value,
                    target_year=target_year,
                )
            )
            continue
        opening_year = _opening_year(spec, reference)
        _refuse_fact_after_target(spec, opening_year, target_year)
        if opening_year == target_year:
            aligned.append(_identity_aligned(spec, reference, opening_year))
            continue
        from_instant = f"{opening_year}-01-01"
        to_instant = f"{target_year}-01-01"
        from_value = parameter_value(parameter_path, from_instant)
        to_value = parameter_value(parameter_path, to_instant)
        factor = to_value / from_value
        metadata = {
            **spec.metadata,
            "uprating_index": expected,
            "uprating_index_basis": UK_ENGINE_INDEX_BASIS,
            "uprating_index_parameter": parameter_path,
            "uprating_index_engine": f"policyengine-uk {_engine_version()}",
            "uprating_index_from_instant": from_instant,
            "uprating_index_to_instant": to_instant,
            "uprating_index_from_value": f"{from_value:.15g}",
            "uprating_index_to_value": f"{to_value:.15g}",
            "uprating_factor": f"{factor:.15g}",
            "ledger_value_before_alignment": f"{spec.value:.15g}",
            "uprating_adjudication": UK_INCOME_UPRATING_ADJUDICATION,
        }
        aligned.append(replace(spec, value=spec.value * factor, metadata=metadata))
    return TargetRegistry(aligned, country="uk")


def align_hmrc_row_by_history_then_projection(
    reference: LedgerTargetReference,
    registry: TargetRegistry,
    *,
    index_concept: str,
    history_path: str,
    projection_path: str,
    dataset_year: int | None = None,
    parameter_value: ParameterValue = engine_parameter_value,
) -> TargetRegistry:
    """Move an amount row by its history index, then the dataset projection's.

    factor = ``history(pivot) / history(opening)`` x ``projection(target) /
    projection(pivot)``, the pivot being the dataset's year held between the
    fact's opening year and the calibration year. Both legs' values and
    instants are written on the spec.
    """

    if reference.uprating_index != index_concept:
        return registry
    if dataset_year is None:
        dataset_year = resolve_uk_year_rule(UK_DATASET_YEAR_RULE)
    target_year = _target_year(reference)
    aligned = []
    for spec in registry.specs:
        opening_year = _opening_year(spec, reference)
        _refuse_fact_after_target(spec, opening_year, target_year)
        if opening_year == target_year:
            aligned.append(_identity_aligned(spec, reference, opening_year))
            continue
        pivot_year = min(max(int(dataset_year), opening_year), target_year)
        instants = {
            "from": f"{opening_year}-01-01",
            "pivot": f"{pivot_year}-01-01",
            "to": f"{target_year}-01-01",
        }
        history = {
            key: parameter_value(history_path, instants[key])
            for key in ("from", "pivot")
        }
        projection = {
            key: parameter_value(projection_path, instants[key])
            for key in ("pivot", "to")
        }
        history_factor = history["pivot"] / history["from"]
        projection_factor = projection["to"] / projection["pivot"]
        factor = history_factor * projection_factor
        metadata = {
            **spec.metadata,
            "uprating_index": index_concept,
            "uprating_index_basis": UK_HISTORY_THEN_PROJECTION_BASIS.format(
                history=history_path, projection=projection_path
            ),
            "uprating_index_engine": f"policyengine-uk {_engine_version()}",
            "uprating_index_from_instant": instants["from"],
            "uprating_index_pivot_instant": instants["pivot"],
            "uprating_index_to_instant": instants["to"],
            "uprating_history_parameter": history_path,
            "uprating_history_from_value": f"{history['from']:.15g}",
            "uprating_history_to_value": f"{history['pivot']:.15g}",
            "uprating_history_factor": f"{history_factor:.15g}",
            "uprating_projection_parameter": projection_path,
            "uprating_projection_from_value": f"{projection['pivot']:.15g}",
            "uprating_projection_to_value": f"{projection['to']:.15g}",
            "uprating_projection_factor": f"{projection_factor:.15g}",
            "uprating_factor": f"{factor:.15g}",
            "ledger_value_before_alignment": f"{spec.value:.15g}",
            "uprating_adjudication": UK_INCOME_UPRATING_ADJUDICATION,
        }
        aligned.append(replace(spec, value=spec.value * factor, metadata=metadata))
    return TargetRegistry(aligned, country="uk")


def _engine_rate_year(month: str) -> int:
    """The engine year whose 1 January value is the rate paid in ``month``."""

    year, number = int(month[:4]), int(month[5:7])
    return year if number >= UK_BENEFIT_UPRATING_MONTH else year - 1


def _align_monthly_count_x_mean(
    spec: Any,
    *,
    parameter_path: str,
    parameter_value: ParameterValue,
    target_year: int,
) -> Any:
    """Restate every month's mean at the calibration year's engine rate.

    A count x mean window averages points on both sides of an April uprating;
    each point's mean moves by ``rate(target) / rate(paid that month)``, so
    only the points paid at an earlier year's rate change (microcosm#1069 R1).
    The window value moves by the count x mean weighted factor, which leaves it
    exactly as compiled when every point is already at the target rate.
    """

    members = json.loads(spec.metadata["ledger_window_count_x_mean_members"])
    to_instant = f"{target_year}-01-01"
    to_value = parameter_value(parameter_path, to_instant)
    weighted = unweighted = 0.0
    restated = []
    for member in members:
        month = str(member["month"])
        if int(month[:4]) > target_year:
            raise ValueError(
                f"UK target {spec.name!r}: the window month {month} falls after "
                f"the calibration year {target_year}; a declared uprating never "
                "moves a value backwards."
            )
        from_instant = f"{_engine_rate_year(month)}-01-01"
        from_value = parameter_value(parameter_path, from_instant)
        factor = to_value / from_value
        product = float(member["count"]) * float(member["mean"])
        weighted += product * factor
        unweighted += product
        restated.append(
            {
                **member,
                "uprating_from_instant": from_instant,
                "uprating_from_value": f"{from_value:.15g}",
                "uprating_factor": f"{factor:.15g}",
            }
        )
    ratio = weighted / unweighted if unweighted else 1.0
    metadata = {
        **spec.metadata,
        "uprating_index": f"{UK_ENGINE_PARAMETER_INDEX_PREFIX}{parameter_path}",
        "uprating_index_basis": UK_ENGINE_MONTHLY_INDEX_BASIS,
        "uprating_index_parameter": parameter_path,
        "uprating_index_engine": f"policyengine-uk {_engine_version()}",
        "uprating_index_to_instant": to_instant,
        "uprating_index_to_value": f"{to_value:.15g}",
        "uprating_window_members": json.dumps(
            restated, sort_keys=True, separators=(",", ":")
        ),
        "uprating_factor": f"{ratio:.15g}",
        "ledger_value_before_alignment": f"{spec.value:.15g}",
        "uprating_adjudication": UK_MONTHLY_UPRATING_ADJUDICATION,
    }
    return replace(spec, value=spec.value * ratio, metadata=metadata)


def _spi_band_lower_edge(spec: Any, reference: LedgerTargetReference) -> int:
    key = f"{_LEDGER_FILTER_PREFIX}total_income_lower_bound"
    raw = str(spec.metadata.get(key) or "").replace(",", "")
    if not raw.isdigit():
        raise ValueError(
            f"UK target {spec.name!r}: uprating_index {reference.uprating_index!r} "
            "needs the SPI total-income band lower bound on the spec "
            f"({key}); found {raw!r}."
        )
    return int(raw)


@cache
def _vendored_itl_rows(concept: str) -> tuple[Mapping[str, Any], ...]:
    """The vendored Table 2.5 rows of one concept, read (and pin-checked) once."""

    return tuple(
        vendored_rows(
            UK_HMRC_TAXPAYER_COUNTS_RESOURCE, concept=concept, period_type="tax_year"
        )
    )


def _refuse_several_bands(spec: Any, reference: LedgerTargetReference) -> None:
    """Refuse a target whose facts are of different income bands.

    A target built from several facts carries the metadata of one of them, so
    the band read from it would be that fact's, and the factor would depend on
    the facts' order. The compiler lists the dimensions the facts don't share.
    Facts of one band, such as two areas', share the band and pass.
    """

    metadata = spec.metadata
    band_dimensions = {
        "total_income_lower_bound",
        "total_income_upper_bound",
        str(metadata.get("ledger_layout_groupby_dimension") or ""),
    }
    varying = json.loads(metadata.get("ledger_aggregation_varying_dimensions") or "[]")
    mixed = sorted(band_dimensions.intersection(varying))
    if mixed:
        raise ValueError(
            f"UK target {spec.name!r}: uprating_index {reference.uprating_index!r} "
            "moves a target by the growth of its one total-income band, but its "
            f"facts differ in {', '.join(mixed)}. Declare one target per band."
        )


_BAND_VALUE_ID = re.compile(r"(?:^|_)band_(\d+)(?:_(\d+|plus))?$")


def _spi_band_edges(
    spec: Any, reference: LedgerTargetReference
) -> tuple[int, int | None, bool]:
    """``(lower, upper, open)`` of the row's band.

    The publisher's value id says which universe the row belongs to: the SPI
    band tables spell a band by its lower edge alone (``band_200000``, upper
    edge implied by the next band), the liabilities and regional tables spell
    both edges (``band_200000_300000``) or an open top (``band_200000_plus``).
    The ledger filters supply the lower edge when the id carries none. All of
    these come from one fact, so a target of several bands is refused.
    """

    _refuse_several_bands(spec, reference)
    lower = _spi_band_lower_edge(spec, reference)
    value_id = str(spec.metadata.get("ledger_layout_groupby_value_id") or "")
    match = _BAND_VALUE_ID.search(value_id)
    if match is None or match.group(2) is None:
        return lower, None, False
    if match.group(2) == "plus":
        return lower, None, True
    return lower, int(match.group(2)), False


def _itl_value(
    rows: list[Mapping[str, Any]],
    *,
    measure_id: str,
    band: tuple[int, int | None],
    opening_year: int,
    spec_name: str,
) -> tuple[float, str]:
    lower, upper = band
    matches = [
        row
        for row in rows
        if str(row.get("measure_id")) == measure_id
        and int((row.get("period") or {}).get("value", -1)) == opening_year
        and (row.get("dimensions") or {}).get("total_income_lower_bound") == lower
        and (row.get("dimensions") or {}).get("total_income_upper_bound") == upper
    ]
    if len(matches) != 1:
        raise ValueError(
            f"UK target {spec_name!r}: Table 2.5 {measure_id} for band "
            f"{lower}-{upper if upper is not None else 'inf'} opening in "
            f"{opening_year} matched {len(matches)} vendored rows; expected one."
        )
    (row,) = matches
    value = float(row["value"])
    if not value > 0:
        raise ValueError(
            f"UK target {spec_name!r}: Table 2.5 {measure_id} is {value!r}."
        )
    return value, str(row.get("source_record_id") or "")


def align_hmrc_row_by_itl_growth(
    reference: LedgerTargetReference,
    registry: TargetRegistry,
    *,
    index_concept: str,
    rows: list[Mapping[str, Any]] | None = None,
) -> TargetRegistry:
    """Move an SPI band row by HMRC's projected growth of a Table 2.5 measure.

    factor = window(measure in target-1, measure in target) / measure in the
    fact's opening year, where the window is the calendar-year weighting of
    ``ledger_targets.CALENDAR_YEAR_WINDOW_WEIGHTS`` and the measure is summed
    over the Table 2.5 bands the SPI band spans. Counts follow taxpayer
    numbers; total income and tax rows (the regional Table 3.11 anchors)
    follow HMRC's projected total income and liabilities in the band, and so
    do the Table 3.6 employment, self-employment and private-pension amounts
    by band (microcosm#1063, 2026-10-02): an amount held in a fixed nominal
    band moves with the band's membership, which a flat national earnings or
    pension index ignores. Under the flat index the GBP 15,000-20,000 band's
    employment amount rose 10.7% from 2023-24 to 2025 while HMRC projects the
    band's total income to fall 2.3%; the SPI tape re-banded under the
    engine's own indices agrees with HMRC's direction. The SPI State Pension
    rows are the exception: they move by their own population's level, not by
    all taxpayers' band growth (``UK_HMRC_STATE_PENSION_AGE_GROWTH_INDEX_CONCEPT``).
    """

    if reference.uprating_index != index_concept:
        return registry
    concept, measure_id = UK_HMRC_ITL_GROWTH_MEASURES[index_concept]
    target_year = _target_year(reference)
    rows = list(_vendored_itl_rows(concept)) if rows is None else rows
    aligned = []
    for spec in registry.specs:
        opening_year = _opening_year(spec, reference)
        _refuse_fact_after_target(spec, opening_year, target_year)
        if opening_year == target_year:
            aligned.append(_identity_aligned(spec, reference, opening_year))
            continue
        lower_edge, upper_edge, open_top = _spi_band_edges(spec, reference)
        try:
            bands = itl_bands_spanned(lower_edge, upper_edge, open_top=open_top)
        except ValueError as error:
            raise ValueError(f"UK target {spec.name!r}: {error}") from error
        years = {opening_year: 0.0}
        record_ids: list[str] = []
        for offset in CALENDAR_YEAR_WINDOW_WEIGHTS:
            years[target_year + offset] = 0.0
        for band in bands:
            for year in years:
                value, record_id = _itl_value(
                    rows,
                    measure_id=measure_id,
                    band=band,
                    opening_year=year,
                    spec_name=spec.name,
                )
                years[year] += value
                record_ids.append(record_id)
        window = sum(
            weight * years[target_year + offset]
            for offset, weight in CALENDAR_YEAR_WINDOW_WEIGHTS.items()
        )
        factor = window / years[opening_year]
        metadata = {
            **spec.metadata,
            "uprating_index": index_concept,
            "uprating_index_basis": UK_HMRC_ITL_GROWTH_BASIS.format(measure=measure_id),
            "uprating_index_resource": UK_HMRC_TAXPAYER_COUNTS_RESOURCE,
            "uprating_index_measure_id": measure_id,
            "uprating_index_itl_bands": ";".join(
                f"{lower}-{upper if upper is not None else 'inf'}"
                for lower, upper in bands
            ),
            "uprating_index_values_by_opening_year": ";".join(
                f"{year}={years[year]:.15g}" for year in sorted(years)
            ),
            "uprating_index_window_weights": ";".join(
                f"{target_year + offset}={weight:.15g}"
                for offset, weight in sorted(CALENDAR_YEAR_WINDOW_WEIGHTS.items())
            ),
            "uprating_index_source_record_ids": ",".join(record_ids),
            "uprating_factor": f"{factor:.15g}",
            "ledger_value_before_alignment": f"{spec.value:.15g}",
            "uprating_adjudication": UK_INCOME_UPRATING_ADJUDICATION,
        }
        aligned.append(replace(spec, value=spec.value * factor, metadata=metadata))
    return TargetRegistry(aligned, country="uk")


def align_hmrc_amount_by_recipient_growth_and_rate(
    reference: LedgerTargetReference,
    registry: TargetRegistry,
    *,
    index_concept: str,
    parameter_path: str,
    count_index_concept: str = UK_HMRC_TAXPAYER_GROWTH_INDEX_CONCEPT,
    parameter_value: ParameterValue = engine_parameter_value,
    rows: list[Mapping[str, Any]] | None = None,
) -> TargetRegistry:
    """Move an SPI amount band row by its recipients' growth and their rate.

    factor = (the recipients' growth, exactly as the count row declaring
    ``count_index_concept`` computes it) x (the engine parameter ratio, exactly
    as the engine-index applier computes it); both component receipts are
    written on the spec.
    """

    if reference.uprating_index != index_concept:
        return registry
    counted = _RECIPIENT_COUNT_APPLIERS[count_index_concept](
        replace(reference, uprating_index=count_index_concept),
        registry,
        rows=rows,
    )
    rated = align_hmrc_row_by_engine_index(
        replace(
            reference,
            uprating_index=f"{UK_ENGINE_PARAMETER_INDEX_PREFIX}{parameter_path}",
        ),
        registry,
        parameter_path=parameter_path,
        parameter_value=parameter_value,
    )
    aligned = []
    for spec, count_spec, rate_spec in zip(
        registry.specs, counted.specs, rated.specs, strict=True
    ):
        count_factor = float(count_spec.metadata["uprating_factor"])
        rate_factor = float(rate_spec.metadata["uprating_factor"])
        factor = count_factor * rate_factor
        count_basis = str(count_spec.metadata["uprating_index_basis"])
        # A fact compiled at its own year reads both halves as identities,
        # which write the instants only.
        rate_receipt = {
            f"uprating_rate_{key}": str(rate_spec.metadata[f"uprating_index_{key}"])
            for key in ("from_instant", "to_instant", "from_value", "to_value")
            if f"uprating_index_{key}" in rate_spec.metadata
        }
        metadata = {
            **count_spec.metadata,
            "uprating_index": index_concept,
            "uprating_index_basis": UK_RECIPIENT_AMOUNT_GROWTH_BASIS.format(
                count_basis=count_basis, parameter=parameter_path
            ),
            "uprating_count_factor": f"{count_factor:.15g}",
            "uprating_rate_parameter": parameter_path,
            **rate_receipt,
            "uprating_rate_factor": f"{rate_factor:.15g}",
            "uprating_factor": f"{factor:.15g}",
            "ledger_value_before_alignment": f"{spec.value:.15g}",
        }
        aligned.append(replace(spec, value=spec.value * factor, metadata=metadata))
    return TargetRegistry(aligned, country="uk")


def _itl_all_ranges_value(
    rows: list[Mapping[str, Any]],
    *,
    measure_id: str,
    opening_year: int,
    spec_name: str,
) -> tuple[float, str]:
    matches = [
        row
        for row in rows
        if str(row.get("measure_id")) == measure_id
        and int((row.get("period") or {}).get("value", -1)) == opening_year
        and not (row.get("dimensions") or {})
    ]
    if len(matches) != 1:
        raise ValueError(
            f"UK target {spec_name!r}: Table 2.5 {measure_id} over all ranges "
            f"opening in {opening_year} matched {len(matches)} vendored rows; "
            "expected one."
        )
    (row,) = matches
    value = float(row["value"])
    if not value > 0:
        raise ValueError(
            f"UK target {spec_name!r}: Table 2.5 {measure_id} is {value!r}."
        )
    return value, str(row.get("source_record_id") or "")


def align_hmrc_row_by_itl_all_band_growth(
    reference: LedgerTargetReference,
    registry: TargetRegistry,
    *,
    index_concept: str,
    rows: list[Mapping[str, Any]] | None = None,
) -> TargetRegistry:
    """Move an unbanded SPI row by HMRC's projected all-ranges growth.

    factor = window(measure in target-1, measure in target) / measure in the
    fact's opening year, over Table 2.5's all-ranges rows: the band appliers'
    rule with every taxpayer in one band.
    """

    if reference.uprating_index != index_concept:
        return registry
    concept, measure_id = UK_HMRC_ITL_ALL_BAND_GROWTH_MEASURES[index_concept]
    target_year = _target_year(reference)
    rows = list(_vendored_itl_rows(concept)) if rows is None else rows
    aligned = []
    for spec in registry.specs:
        opening_year = _opening_year(spec, reference)
        _refuse_fact_after_target(spec, opening_year, target_year)
        if opening_year == target_year:
            aligned.append(_identity_aligned(spec, reference, opening_year))
            continue
        years = {opening_year: 0.0}
        for offset in CALENDAR_YEAR_WINDOW_WEIGHTS:
            years[target_year + offset] = 0.0
        record_ids: list[str] = []
        for year in years:
            value, record_id = _itl_all_ranges_value(
                rows,
                measure_id=measure_id,
                opening_year=year,
                spec_name=spec.name,
            )
            years[year] = value
            record_ids.append(record_id)
        window = sum(
            weight * years[target_year + offset]
            for offset, weight in CALENDAR_YEAR_WINDOW_WEIGHTS.items()
        )
        factor = window / years[opening_year]
        metadata = {
            **spec.metadata,
            "uprating_index": index_concept,
            "uprating_index_basis": UK_HMRC_ITL_ALL_BAND_GROWTH_BASIS.format(
                measure=measure_id
            ),
            "uprating_index_resource": UK_HMRC_TAXPAYER_COUNTS_RESOURCE,
            "uprating_index_measure_id": measure_id,
            "uprating_index_values_by_opening_year": ";".join(
                f"{year}={years[year]:.15g}" for year in sorted(years)
            ),
            "uprating_index_window_weights": ";".join(
                f"{target_year + offset}={weight:.15g}"
                for offset, weight in sorted(CALENDAR_YEAR_WINDOW_WEIGHTS.items())
            ),
            "uprating_index_source_record_ids": ",".join(record_ids),
            "uprating_factor": f"{factor:.15g}",
            "ledger_value_before_alignment": f"{spec.value:.15g}",
            "uprating_adjudication": UK_INCOME_UPRATING_ADJUDICATION,
        }
        aligned.append(replace(spec, value=spec.value * factor, metadata=metadata))
    return TargetRegistry(aligned, country="uk")


def _itl_age_value(
    rows: list[Mapping[str, Any]],
    *,
    measure_id: str,
    geography_id: str,
    year: int,
    spec_name: str,
) -> tuple[float, str]:
    matches = [
        row
        for row in rows
        if str(row.get("measure_id")) == measure_id
        and int((row.get("period") or {}).get("value", -1)) == year
        and str((row.get("geography") or {}).get("id")) == geography_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"UK target {spec_name!r}: Income Tax liabilities {measure_id} for "
            f"{geography_id} in {year} matched {len(matches)} vendored rows; "
            "expected one."
        )
    (row,) = matches
    value = float(row["value"])
    if not value > 0:
        raise ValueError(
            f"UK target {spec_name!r}: Income Tax liabilities {measure_id} for "
            f"{geography_id} in {year} is {value!r}."
        )
    return value, str(row.get("source_record_id") or "")


def align_hmrc_row_by_resident_state_pension_age_growth(
    reference: LedgerTargetReference,
    registry: TargetRegistry,
    *,
    index_concept: str = UK_HMRC_STATE_PENSION_AGE_GROWTH_INDEX_CONCEPT,
    rows: list[Mapping[str, Any]] | None = None,
) -> TargetRegistry:
    """Move an SPI State Pension band row by the State Pension age level.

    factor = window(resident taxpayers of State Pension age in target-1,
    target) / United Kingdom taxpayers of State Pension age in the fact's
    opening year, the window over the twelve region-tier areas of Table 2.2
    and the opening count from Table 2.1. It is the same for every band, so
    the rows keep their 2023-24 shares of the level the
    ``hmrc.itl.state_pension_age_taxpayers`` rows bind (microcosm#1069).
    """

    if reference.uprating_index != index_concept:
        return registry
    target_year = _target_year(reference)
    rows = (
        list(_vendored_itl_rows(UK_HMRC_TAXPAYER_COUNT_CONCEPT))
        if rows is None
        else rows
    )
    value = partial(
        _itl_age_value, rows, measure_id=UK_HMRC_STATE_PENSION_AGE_MEASURE_ID
    )
    areas = tuple(code for _, code in UK_REGION_TIER)
    aligned = []
    for spec in registry.specs:
        opening_year = _opening_year(spec, reference)
        _refuse_fact_after_target(spec, opening_year, target_year)
        if opening_year == target_year:
            aligned.append(_identity_aligned(spec, reference, opening_year))
            continue
        opening, opening_id = value(
            geography_id=UK_HMRC_ITL_UK_GEOGRAPHY_ID,
            year=opening_year,
            spec_name=spec.name,
        )
        record_ids = [opening_id]
        united_kingdom: dict[int, float] = {}
        resident: dict[int, float] = {}
        for offset in CALENDAR_YEAR_WINDOW_WEIGHTS:
            year = target_year + offset
            united_kingdom[year], record_id = value(
                geography_id=UK_HMRC_ITL_UK_GEOGRAPHY_ID,
                year=year,
                spec_name=spec.name,
            )
            record_ids.append(record_id)
            resident[year] = 0.0
            for area in areas:
                area_value, record_id = value(
                    geography_id=area, year=year, spec_name=spec.name
                )
                resident[year] += area_value
                record_ids.append(record_id)
            if resident[year] > united_kingdom[year]:
                raise ValueError(
                    f"UK target {spec.name!r}: the twelve region-tier areas hold "
                    f"{resident[year]!r} Income Tax payers of State Pension age in "
                    f"{year}, more than the United Kingdom's "
                    f"{united_kingdom[year]!r}; the areas are part of it."
                )
        uk_window = sum(
            weight * united_kingdom[target_year + offset]
            for offset, weight in CALENDAR_YEAR_WINDOW_WEIGHTS.items()
        )
        resident_window = sum(
            weight * resident[target_year + offset]
            for offset, weight in CALENDAR_YEAR_WINDOW_WEIGHTS.items()
        )
        factor = resident_window / opening
        metadata = {
            **spec.metadata,
            "uprating_index": index_concept,
            "uprating_index_basis": UK_HMRC_STATE_PENSION_AGE_GROWTH_BASIS,
            "uprating_index_resource": UK_HMRC_TAXPAYER_COUNTS_RESOURCE,
            "uprating_index_measure_id": UK_HMRC_STATE_PENSION_AGE_MEASURE_ID,
            "uprating_index_resident_geographies": ";".join(areas),
            "uprating_index_united_kingdom_values_by_year": ";".join(
                f"{year}={amount:.15g}"
                for year, amount in sorted(
                    {opening_year: opening, **united_kingdom}.items()
                )
            ),
            "uprating_index_resident_values_by_year": ";".join(
                f"{year}={amount:.15g}" for year, amount in sorted(resident.items())
            ),
            "uprating_index_window_weights": ";".join(
                f"{target_year + offset}={weight:.15g}"
                for offset, weight in sorted(CALENDAR_YEAR_WINDOW_WEIGHTS.items())
            ),
            "uprating_index_united_kingdom_growth": f"{uk_window / opening:.15g}",
            "uprating_index_resident_share": f"{resident_window / uk_window:.15g}",
            "uprating_index_source_record_ids": ",".join(record_ids),
            "uprating_factor": f"{factor:.15g}",
            "ledger_value_before_alignment": f"{spec.value:.15g}",
            "uprating_adjudication": UK_INCOME_UPRATING_ADJUDICATION,
        }
        aligned.append(replace(spec, value=spec.value * factor, metadata=metadata))
    return TargetRegistry(aligned, country="uk")


#: The count appliers an amount row's recipients can grow by.
_RECIPIENT_COUNT_APPLIERS: Mapping[str, Callable[..., TargetRegistry]] = {
    UK_HMRC_TAXPAYER_GROWTH_INDEX_CONCEPT: partial(
        align_hmrc_row_by_itl_growth,
        index_concept=UK_HMRC_TAXPAYER_GROWTH_INDEX_CONCEPT,
    ),
    UK_HMRC_STATE_PENSION_AGE_GROWTH_INDEX_CONCEPT: (
        align_hmrc_row_by_resident_state_pension_age_growth
    ),
    UK_HMRC_TAXPAYER_GROWTH_ALL_BANDS_INDEX_CONCEPT: partial(
        align_hmrc_row_by_itl_all_band_growth,
        index_concept=UK_HMRC_TAXPAYER_GROWTH_ALL_BANDS_INDEX_CONCEPT,
    ),
}


def _obr_savings_income_growth(
    rows: list[Mapping[str, Any]],
) -> dict[int, tuple[float, str]]:
    """Each fiscal year's growth on a year earlier, in per cent, by opening year."""

    growth: dict[int, tuple[float, str]] = {}
    for row in rows:
        if str(row.get("measure_id")) != UK_OBR_SAVINGS_INCOME_GROWTH_MEASURE:
            continue
        year = int((row.get("period") or {}).get("value", -1))
        if year in growth:
            raise ValueError(
                f"{UK_OBR_SAVINGS_INCOME_GROWTH_RESOURCE}: fiscal year {year} has "
                "more than one savings income growth row."
            )
        value = float(row["value"])
        if not value > -100.0:
            raise ValueError(
                f"{UK_OBR_SAVINGS_INCOME_GROWTH_RESOURCE}: fiscal year {year}'s "
                f"growth {value!r} would leave no savings income."
            )
        growth[year] = (value, str(row.get("source_record_id") or ""))
    return growth


def _savings_income_level(
    growth: Mapping[int, tuple[float, str]],
    *,
    opening_year: int,
    year: int,
    spec_name: str,
    used: dict[int, tuple[float, str]],
) -> float:
    """Savings income in fiscal ``year`` over the fact's year, the growth chained."""

    value = 1.0
    for later in range(opening_year + 1, year + 1):
        if later not in growth:
            raise ValueError(
                f"UK target {spec_name!r}: {UK_OBR_SAVINGS_INCOME_GROWTH_RESOURCE} "
                f"has no savings income growth for fiscal year {later}."
            )
        used[later] = growth[later]
        value *= 1.0 + growth[later][0] / 100.0
    return value


def uk_obr_savings_income_level(
    opening_year: int,
    year: int,
    *,
    rows: list[Mapping[str, Any]] | None = None,
) -> tuple[float, dict[int, tuple[float, str]]]:
    """Savings income in fiscal ``year`` over fiscal ``opening_year``.

    The OBR's growth rates chained between the two fiscal years, read from
    the vendored resource the SPI savings rows grow by; returns the level and
    each year's growth with its source record. The SPI income stage rebases
    its donors' savings to the frame's year on it (microcosm#1418 savings
    follow-up). A year the resource does not carry is refused.
    """

    if rows is None:
        rows = list(
            vendored_rows(
                UK_OBR_SAVINGS_INCOME_GROWTH_RESOURCE,
                concept=UK_OBR_SAVINGS_INCOME_GROWTH_CONCEPT,
                period_type="fiscal_year",
            )
        )
    if int(year) < int(opening_year):
        raise ValueError(
            f"The OBR savings income path runs forward only: fiscal year {year} "
            f"is before {opening_year}."
        )
    growth = _obr_savings_income_growth(rows)
    used: dict[int, tuple[float, str]] = {}
    level = _savings_income_level(
        growth,
        opening_year=int(opening_year),
        year=int(year),
        spec_name="SPI donor savings",
        used=used,
    )
    return level, used


def align_hmrc_row_by_obr_savings_income_growth(
    reference: LedgerTargetReference,
    registry: TargetRegistry,
    *,
    rows: list[Mapping[str, Any]] | None = None,
) -> TargetRegistry:
    """Move an SPI row by the OBR's forecast growth of savings income.

    The level of each fiscal year over the fact's is the product of the
    growth rates between them; the factor is the calendar-year window of the
    two fiscal years overlapping the target year, by the months each
    contributes (``CALENDAR_YEAR_WINDOW_WEIGHTS``). A year the resource does
    not carry is refused.
    """

    if reference.uprating_index != UK_OBR_SAVINGS_INCOME_GROWTH_INDEX_CONCEPT:
        return registry
    target_year = _target_year(reference)
    if rows is None:
        rows = list(
            vendored_rows(
                UK_OBR_SAVINGS_INCOME_GROWTH_RESOURCE,
                concept=UK_OBR_SAVINGS_INCOME_GROWTH_CONCEPT,
                period_type="fiscal_year",
            )
        )
    growth = _obr_savings_income_growth(rows)
    aligned = []
    for spec in registry.specs:
        opening_year = _opening_year(spec, reference)
        _refuse_fact_after_target(spec, opening_year, target_year)
        if opening_year == target_year:
            aligned.append(_identity_aligned(spec, reference, opening_year))
            continue
        used: dict[int, tuple[float, str]] = {}
        factor = sum(
            weight
            * _savings_income_level(
                growth,
                opening_year=opening_year,
                year=target_year + offset,
                spec_name=spec.name,
                used=used,
            )
            for offset, weight in CALENDAR_YEAR_WINDOW_WEIGHTS.items()
        )
        metadata = {
            **spec.metadata,
            "uprating_index": UK_OBR_SAVINGS_INCOME_GROWTH_INDEX_CONCEPT,
            "uprating_index_basis": UK_OBR_SAVINGS_INCOME_GROWTH_BASIS,
            "uprating_index_resource": UK_OBR_SAVINGS_INCOME_GROWTH_RESOURCE,
            "uprating_index_measure_id": UK_OBR_SAVINGS_INCOME_GROWTH_MEASURE,
            "uprating_index_growth_by_year": ";".join(
                f"{year}={used[year][0]:.15g}" for year in sorted(used)
            ),
            "uprating_index_window_weights": ";".join(
                f"{target_year + offset}={weight:.15g}"
                for offset, weight in sorted(CALENDAR_YEAR_WINDOW_WEIGHTS.items())
            ),
            "uprating_index_source_record_ids": ",".join(
                used[year][1] for year in sorted(used)
            ),
            "uprating_factor": f"{factor:.15g}",
            "ledger_value_before_alignment": f"{spec.value:.15g}",
            "uprating_adjudication": UK_OBR_SAVINGS_INCOME_GROWTH_ADJUDICATION,
        }
        aligned.append(replace(spec, value=spec.value * factor, metadata=metadata))
    return TargetRegistry(aligned, country="uk")


def hmrc_uprating_appliers() -> dict[str, Any]:
    """The appliers this module contributes to ``UK_UPRATING_APPLIERS``."""

    appliers: dict[str, Any] = {
        f"{UK_ENGINE_PARAMETER_INDEX_PREFIX}{path}": partial(
            align_hmrc_row_by_engine_index, parameter_path=path
        )
        for path in UK_ENGINE_INDEX_PARAMETERS
    }
    for index_concept in UK_HMRC_ITL_GROWTH_MEASURES:
        appliers[index_concept] = partial(
            align_hmrc_row_by_itl_growth, index_concept=index_concept
        )
    for index_concept in UK_HMRC_ITL_ALL_BAND_GROWTH_MEASURES:
        appliers[index_concept] = partial(
            align_hmrc_row_by_itl_all_band_growth, index_concept=index_concept
        )
    appliers[UK_HMRC_STATE_PENSION_AGE_GROWTH_INDEX_CONCEPT] = (
        align_hmrc_row_by_resident_state_pension_age_growth
    )
    appliers[UK_SPI_STATE_PENSION_AGE_AMOUNT_INDEX_CONCEPT] = partial(
        align_hmrc_amount_by_recipient_growth_and_rate,
        index_concept=UK_SPI_STATE_PENSION_AGE_AMOUNT_INDEX_CONCEPT,
        parameter_path=UK_SPI_STATE_PENSION_RATE_PARAMETER,
        count_index_concept=UK_HMRC_STATE_PENSION_AGE_GROWTH_INDEX_CONCEPT,
    )
    appliers[UK_SPI_SELF_EMPLOYMENT_BAND_AMOUNT_INDEX_CONCEPT] = partial(
        align_hmrc_amount_by_recipient_growth_and_rate,
        index_concept=UK_SPI_SELF_EMPLOYMENT_BAND_AMOUNT_INDEX_CONCEPT,
        parameter_path=UK_SPI_SELF_EMPLOYMENT_PROFIT_PARAMETER,
        count_index_concept=UK_HMRC_TAXPAYER_GROWTH_ALL_BANDS_INDEX_CONCEPT,
    )
    appliers[UK_SPI_SAVINGS_INTEREST_INDEX_CONCEPT] = partial(
        align_hmrc_row_by_history_then_projection,
        index_concept=UK_SPI_SAVINGS_INTEREST_INDEX_CONCEPT,
        history_path=UK_SPI_SAVINGS_INTEREST_HISTORY_PARAMETER,
        projection_path=UK_SPI_SAVINGS_INTEREST_PROJECTION_PARAMETER,
    )
    appliers[UK_OBR_SAVINGS_INCOME_GROWTH_INDEX_CONCEPT] = (
        align_hmrc_row_by_obr_savings_income_growth
    )
    return appliers


def align_hmrc_count_row_by_taxpayer_growth(
    reference: LedgerTargetReference,
    registry: TargetRegistry,
    *,
    count_rows: list[Mapping[str, Any]] | None = None,
) -> TargetRegistry:
    """The taxpayer-count index, kept under its own name for the SPI count rows."""

    return align_hmrc_row_by_itl_growth(
        reference,
        registry,
        index_concept=UK_HMRC_TAXPAYER_GROWTH_INDEX_CONCEPT,
        rows=count_rows,
    )


__all__ = [
    "SPI_BAND_TO_ITL_BANDS",
    "UK_HMRC_ITL_UK_GEOGRAPHY_ID",
    "UK_HMRC_STATE_PENSION_AGE_GROWTH_INDEX_CONCEPT",
    "UK_HMRC_STATE_PENSION_AGE_MEASURE_ID",
    "UK_SPI_STATE_PENSION_AGE_AMOUNT_INDEX_CONCEPT",
    "UK_SPI_STATE_PENSION_RATE_PARAMETER",
    "UK_SPI_SAVINGS_INTEREST_HISTORY_PARAMETER",
    "UK_SPI_SAVINGS_INTEREST_INDEX_CONCEPT",
    "UK_SPI_SAVINGS_INTEREST_PROJECTION_PARAMETER",
    "UK_SPI_SELF_EMPLOYMENT_BAND_AMOUNT_INDEX_CONCEPT",
    "UK_SPI_SELF_EMPLOYMENT_PROFIT_PARAMETER",
    "UK_OBR_SAVINGS_INCOME_GROWTH_CONCEPT",
    "UK_OBR_SAVINGS_INCOME_GROWTH_INDEX_CONCEPT",
    "UK_OBR_SAVINGS_INCOME_GROWTH_RESOURCE",
    "align_hmrc_amount_by_recipient_growth_and_rate",
    "align_hmrc_row_by_obr_savings_income_growth",
    "align_hmrc_row_by_history_then_projection",
    "UK_ENGINE_INDEX_CONCEPTS",
    "UK_ENGINE_INDEX_PARAMETERS",
    "UK_ENGINE_PARAMETER_INDEX_PREFIX",
    "UK_HMRC_TAXPAYER_COUNTS_RESOURCE",
    "UK_HMRC_ITL_GROWTH_MEASURES",
    "UK_HMRC_TAXPAYER_GROWTH_INDEX_CONCEPT",
    "UK_HMRC_TOTAL_INCOME_GROWTH_INDEX_CONCEPT",
    "UK_HMRC_TOTAL_TAX_GROWTH_INDEX_CONCEPT",
    "align_hmrc_count_row_by_taxpayer_growth",
    "align_hmrc_row_by_engine_index",
    "align_hmrc_row_by_itl_growth",
    "align_hmrc_row_by_resident_state_pension_age_growth",
    "itl_bands_spanned",
    "engine_parameter_pins",
    "engine_parameter_value",
    "installed_engine_version",
    "live_engine_parameter_value",
    "hmrc_uprating_appliers",
    "uk_obr_savings_income_level",
]
