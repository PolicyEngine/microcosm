"""Two engine-free Social Security rows: microcosm#957 against SSA, and the G test.

Both rows read committed captures of SSA publications (listed in the
static-aging backcast's ``captures.json``, digests checked on read) and
constants whose sources are stated beside them. Neither runs an engine or
reads a frame, and neither is a registered test: no tolerance or pass rule is
set, so each reports numbers, not a verdict. A captures mapping given to a
row is read once, as the manifest is. The parsers and derivation helpers
(the snapshot, AWI, COLA and by-age readers, :func:`fixed_age_growth`) take
their arguments as given, as the harness's US file parsers do: the rows call
them only with committed captures and the values read from them.

* :func:`published_run_row` scores the retired-worker figures that microcosm#957
  published for 2025 (static aging, and the engine's uniform extension, both
  from a 2024 base) against SSA's retired-worker outturn, December 2024 to
  December 2025 and on a two-point calendar-year approximation.
* :func:`fixed_age_growth_table` compares G(a, d to t), the growth that wage
  indexing at eligibility and the COLAs give a retired worker's benefit at a
  fixed age a, with the growth of SSA's average retired-worker benefit at that
  age, December 2014 to 2019 and December 2019 to 2024.

``docs/static-aging-social-security-rows.md`` shows both tables and their
limits.
"""

from __future__ import annotations

import calendar
import html
import math
import re
from collections.abc import Mapping
from decimal import Decimal

import pandas as pd

from microcosm.build.us_runtime.static_aging_backcast import (
    Capture,
    _read_captures,
    load_captures,
    read_capture,
)
from microcosm.calibrate.backcast import (
    BackcastInputError,
    _as_float,
    _is_integer,
    _typed,
)

__all__ = [
    "AWI_CAPTURE",
    "COLA_CAPTURE",
    "ENGINE_CBO_SOCIAL_SECURITY",
    "ENGINE_POPULATION",
    "PUBLISHED_2025",
    "PUBLISHED_RUN_ENGINE_COMMIT",
    "PUBLISHED_RUN_PR",
    "SUPPLEMENT_CAPTURES",
    "TABLE_5A11_COLUMNS",
    "awi_series",
    "cola_series",
    "fixed_age_growth",
    "G_AGE_BANDS",
    "fixed_age_growth_bands",
    "fixed_age_growth_table",
    "published_run_base",
    "published_run_row",
    "retired_workers_by_age",
    "snapshot_capture",
    "snapshot_retired_workers",
    "ssa_retired_worker_outturn",
]

# --------------------------------------------------------------------------
# The microcosm#957 row
# --------------------------------------------------------------------------

#: The pull request whose body publishes the 2025 figures below.
PUBLISHED_RUN_PR = "https://github.com/PolicyEngine/microcosm/pull/957"
#: The policyengine-us commit microcosm#957's run used (pyproject version 2.6.15 plus
#: the cycle fix in policyengine-us#9539), as its body records.
PUBLISHED_RUN_ENGINE_COMMIT = "909176a9402c41a29f8722d7428888febfe2c8af"

#: microcosm#957's published 2025 rows, from the base ``populace-us-2024-spm-20260909``:
#: persons with ``social_security_retirement`` above zero (millions) and
#: their mean annual retirement benefit (dollars). ``uniform`` is the
#: engine's own extension of the 2024 base; ``static_aging`` reweights to
#: SSA's projected age-by-sex cells and factors each column to its total.
PUBLISHED_2025: Mapping[str, tuple[float, float]] = {
    "static_aging": (53.47842424301629, 22498.045691855747),
    "uniform": (52.385125678137534, 22967.58896277197),
}

#: policyengine-us parameters at :data:`PUBLISHED_RUN_ENGINE_COMMIT`:
#: ``calibration/gov/census/populations/total.yaml`` (persons) and
#: ``calibration/gov/cbo/social_security.yaml`` (dollars). At that commit
#: ``social_security_retirement`` uprates by the IRS SOI Social Security
#: series, which extends past 2021 by the CBO series, and
#: ``tools/per_capita_uprating.py`` divides it by the population while the
#: weights grow with the population.
ENGINE_POPULATION: Mapping[int, int] = {2024: 346_588_000, 2025: 349_806_000}
ENGINE_CBO_SOCIAL_SECURITY: Mapping[int, int] = {
    2024: 1_454_424_000_000,
    2025: 1_575_309_000_000,
    2030: 2_082_769_000_000,
    2035: 2_631_845_000_000,
}


def published_run_base() -> tuple[float, float]:
    """The 2024 base of microcosm#957's retired-worker rows, inferred.

    microcosm#957 publishes no 2024 figures (its rows are 2025, 2030 and 2035). Under
    the engine's uniform extension the weights grow with the population and
    each record's benefit grows with the per-capita Social Security series,
    so the 2024 count is the 2025
    uniform count divided by population growth, and the 2024 average is the
    2025 uniform average divided by per-capita growth. Returns
    ``(recipients in millions, mean annual benefit in dollars)``.
    """
    population = ENGINE_POPULATION[2025] / ENGINE_POPULATION[2024]
    per_capita = (
        ENGINE_CBO_SOCIAL_SECURITY[2025] / ENGINE_CBO_SOCIAL_SECURITY[2024]
    ) / population
    count, average = PUBLISHED_2025["uniform"]
    return count / population, average / per_capita


def snapshot_capture(year: int, month: int) -> str:
    """The committed Monthly Statistical Snapshot for ``month`` of ``year``."""
    return f"ssa_stat_snapshot_{year}-{month:02d}.html"


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


#: Digits as a publication writes them: grouped by commas in threes, or
#: not grouped at all. A misplaced comma ("1,2345") is refused, not dropped.
_DIGITS = r"(?:\d{1,3}(?:,\d{3})+|\d+)"


def _number(text: str, what: str) -> float:
    """A published value as the float of the decimal it writes, refused
    when a float does not hold it to one part in 2**53 (a long decimal
    below a float's normal range would round, and two of them to one)."""
    if not re.fullmatch(rf"{_DIGITS}(\.\d+)?", text):
        raise BackcastInputError(f"{what} is {text!r}, not a number.")
    cleaned = text.replace(",", "")
    number = _as_float(Decimal(cleaned))
    if number is None:
        raise BackcastInputError(
            f"{what} is {text!r}, which a float does not hold to one part in 2**53."
        )
    return number


def _count(text: str, what: str) -> int:
    """A published count, read from its digits as a whole number: a
    fractional one is refused, not truncated."""
    cleaned = text.replace(",", "") if re.fullmatch(_DIGITS, text) else text
    if not re.fullmatch(r"\d+", cleaned):
        raise BackcastInputError(f"{what} is {text!r}, not a whole number.")
    return int(cleaned)


def snapshot_retired_workers(data: bytes, year: int, month: int) -> tuple[int, float]:
    """Snapshot Table 2's retired-worker row for ``month`` of ``year``.

    Returns ``(beneficiaries in thousands, average monthly benefit in
    dollars)``: the published count and average columns.
    """
    if not (_is_integer(year) and _is_integer(month) and 1 <= month <= 12):
        raise BackcastInputError(
            "A snapshot is read for an integer year and a month from 1 to 12, "
            f"not {_typed(year)} and {_typed(month)}."
        )
    year, month = int(year), int(month)
    page = data.decode("utf-8")
    match = re.search(r'id="table2">(.*?)</table>', page, flags=re.S)
    if match is None:
        raise BackcastInputError("The snapshot has no Table 2.")
    table = match.group(1)
    caption = re.search(r"<caption>(.*?)</caption>", table, flags=re.S)
    period = f"{calendar.month_name[month]} {year}"
    if caption is None or period not in _text(caption.group(1)):
        raise BackcastInputError(
            f"Snapshot Table 2 does not describe {period}: "
            f"{_text(caption.group(1)) if caption else 'no caption'}."
        )
    rows = re.findall(
        r"<th[^>]*>\s*Retired workers\s*</th>(.*?)</tr>", table, flags=re.S
    )
    if len(rows) != 1:
        raise BackcastInputError(
            f"Snapshot Table 2 has {len(rows)} retired-worker rows, not one."
        )
    cells = {
        headers.split()[-1]: _text(value)
        for headers, value in re.findall(
            r'<td headers="([^"]+)">(.*?)</td>', rows[0], flags=re.S
        )
    }
    if "c5" not in cells or "c4" not in cells:
        raise BackcastInputError("Snapshot Table 2's retired-worker row lacks a value.")
    count = _count(cells["c5"], "Retired workers (thousands)")
    return count, _number(cells["c4"], "Retired workers' average benefit")


#: Snapshot months the outturn reads: December 2023 to 2025, and November
#: 2024 and 2025 for the calendar-year approximation.
_OUTTURN_MONTHS = ((2023, 12), (2024, 11), (2024, 12), (2025, 11), (2025, 12))


def ssa_retired_worker_outturn(
    captures: Mapping[str, Capture] | None = None,
) -> dict[str, tuple[float, float]]:
    """SSA's retired-worker growth from 2024 to 2025, on two bases.

    Returns ``basis -> (count growth, average growth)`` as rates (0.03 is
    3%):

    * ``december``: December 2024 to December 2025, SSA's stocks.
    * ``calendar_two_point``: for each year t, the mean of December t-1 and
      November t, the first and last benefit months paid in calendar year t
      (December's benefits are paid in January). It approximates the
      calendar-year mean, the concept of a survey's annual receipt, from two
      of its twelve months.
    """
    captures = load_captures() if captures is None else _read_captures(captures)
    value = {
        (year, month): snapshot_retired_workers(
            read_capture(snapshot_capture(year, month), captures), year, month
        )
        for year, month in _OUTTURN_MONTHS
    }

    def growth(later: tuple[float, float], earlier: tuple[float, float]):
        (later_count, later_average), (count, average) = later, earlier
        return later_count / count - 1, later_average / average - 1

    def calendar_mean(year: int) -> tuple[float, float]:
        (first_count, first_average) = value[(year - 1, 12)]
        (last_count, last_average) = value[(year, 11)]
        return (first_count + last_count) / 2, (first_average + last_average) / 2

    return {
        "december": growth(value[(2025, 12)], value[(2024, 12)]),
        "calendar_two_point": growth(calendar_mean(2025), calendar_mean(2024)),
    }


def published_run_row(
    captures: Mapping[str, Capture] | None = None,
) -> pd.DataFrame:
    """microcosm#957's 2024-to-2025 retired-worker growth against SSA's outturn.

    One row per method (``static_aging``, ``uniform``) and per SSA basis
    (``ssa_december``, ``ssa_calendar_two_point``), with count and average
    growth as rates. Method rows add their gaps to each basis (method minus
    SSA, in rate units). The method rows' base is :func:`published_run_base`.
    """
    base_count, base_average = published_run_base()
    outturn = ssa_retired_worker_outturn(captures)
    rows = []
    for method, (count, average) in PUBLISHED_2025.items():
        row = {
            "row": method,
            "count_growth": count / base_count - 1,
            "average_growth": average / base_average - 1,
        }
        for basis, (ssa_count, ssa_average) in outturn.items():
            row[f"count_gap_{basis}"] = row["count_growth"] - ssa_count
            row[f"average_gap_{basis}"] = row["average_growth"] - ssa_average
        rows.append(row)
    for basis, (ssa_count, ssa_average) in outturn.items():
        rows.append(
            {
                "row": f"ssa_{basis}",
                "count_growth": ssa_count,
                "average_growth": ssa_average,
            }
        )
    return pd.DataFrame(rows).set_index("row")


# --------------------------------------------------------------------------
# The G test
# --------------------------------------------------------------------------

AWI_CAPTURE = "ssa_oact_awi_series.html"
COLA_CAPTURE = "ssa_oact_cola_series.html"
#: Annual Statistical Supplement section 5.A pages by the December their
#: Table 5.A1.1 describes.
SUPPLEMENT_CAPTURES: Mapping[int, str] = {
    2014: "ssa_supplement_2015_table5a.html",
    2019: "ssa_supplement_2020_table5a.html",
    2024: "ssa_supplement_2025_table5a.html",
}
#: Single ages Table 5.A1.1 publishes; above 89 it publishes age bands.
SINGLE_AGES = tuple(range(62, 90))
#: Periods the G test compares, December to December.
G_TEST_PERIODS = ((2014, 2019), (2019, 2024))
#: Age bands the G discussion summarizes.
G_AGE_BANDS = ((62, 66), (67, 77), (78, 89))
#: Retirement eligibility is at 62; wages are indexed to two years before.
ELIGIBILITY_AGE = 62
INDEXING_LAG = 2


def _year_series(data: bytes, what: str) -> dict[int, float]:
    page = data.decode("utf-8")
    pairs = re.findall(
        r'<td align="left">\s*(\d{4})\s*(?:<small>.*?</small>)?\s*</td>\s*'
        r'<td align="right">\s*([\d,.]+)\s*</td>',
        page,
        flags=re.S,
    )
    series: dict[int, float] = {}
    for year, value in pairs:
        if int(year) in series:
            raise BackcastInputError(f"The {what} series repeats {year}.")
        series[int(year)] = _number(value, f"The {what} for {year}")
    if not series:
        raise BackcastInputError(f"The {what} page has no year-value table.")
    years = sorted(series)
    if years != list(range(years[0], years[-1] + 1)):
        raise BackcastInputError(f"The {what} series has gaps: {years}.")
    return series


def awi_series(data: bytes) -> dict[int, float]:
    """SSA's national average wage index by year."""
    return _year_series(data, "average wage index")


def cola_series(data: bytes) -> dict[int, float]:
    """SSA's COLAs by year, as rates: the COLA for year y is effective with
    benefits payable for December y (since 1983)."""
    return {year: value / 100 for year, value in _year_series(data, "COLA").items()}


def fixed_age_growth(
    age: int,
    base_year: int,
    target_year: int,
    awi: Mapping[int, float],
    cola: Mapping[int, float],
    *,
    basis: str = "december",
) -> float:
    """G(a, d to t): benefit growth for a retired worker of fixed age a.

    A worker aged a at the end of year y reached 62 in E = y - a + 62. Their
    PIA is proportional to AWI(E - 2) when relative earnings are held fixed
    (bend points and indexed earnings both scale with it), and COLAs apply
    from December E. So, with C(y) the cumulative COLA through December y:

    * ``december`` (December stocks): G = AWI(E_t - 2) / AWI(E_d - 2) x
      [C(t) / C(E_t - 1)] / [C(d) / C(E_d - 1)];
    * ``january`` (benefits paid in the calendar year, the convention of
      the design's figures): C(t - 1) and C(d - 1) replace C(t) and C(d).

    The claiming factor is held fixed.
    """
    if basis not in ("december", "january"):
        raise BackcastInputError(f"Unknown basis {basis!r}.")
    shift = 0 if basis == "december" else 1

    def cumulative(through: int, after: int) -> float:
        # COLAs effective December after+1 .. December through.
        missing = [y for y in range(after + 1, through + 1) if y not in cola]
        if missing or after + 1 < 1983:
            raise BackcastInputError(f"No December COLA for {missing or after + 1}.")
        return math.prod(1 + cola[y] for y in range(after + 1, through + 1))

    def level(year: int) -> float:
        eligible = year - age + ELIGIBILITY_AGE
        indexing = eligible - INDEXING_LAG
        if indexing not in awi:
            raise BackcastInputError(f"No average wage index for {indexing}.")
        return awi[indexing] * cumulative(year - shift, eligible - 1)

    return level(target_year) / level(base_year)


#: Table 5.A1.1's column headings under each group spanner.
TABLE_5A11_COLUMNS = ("Number", "Average monthly benefit (dollars)")


def _all_retired_workers_columns(table: str) -> tuple[int, int]:
    """Where Table 5.A1.1's "All retired workers" columns sit in a data row.

    Reads the two heading rows: the first holds the "Age" stub heading and one
    spanner per group, the second the columns under each spanner. Returns
    ``(offset of the group's first value cell, value cells per row)``.
    """
    head = re.search(r"<thead[^>]*>(.*?)</thead>", table, flags=re.S)
    if head is None:
        raise BackcastInputError("Table 5.A1.1 has no heading rows.")
    head_rows = re.findall(r"<tr[^>]*>(.*?)</tr>", head.group(1), flags=re.S)
    if len(head_rows) != 2:
        raise BackcastInputError(
            f"Table 5.A1.1 has {len(head_rows)} heading rows, not two."
        )
    cells = re.findall(r"<th([^>]*)>(.*?)</th>", head_rows[0], flags=re.S)
    if not cells or _text(cells[0][1]) != "Age":
        raise BackcastInputError("Table 5.A1.1's first heading is not 'Age'.")
    offset = 0
    found: int | None = None
    for attributes, text in cells[1:]:
        span = re.search(r'colspan="(\d+)"', attributes)
        width = int(span.group(1)) if span else 1
        if _text(text) == "All retired workers":
            if found is not None:
                raise BackcastInputError(
                    "Table 5.A1.1 has two 'All retired workers' groups."
                )
            if width != len(TABLE_5A11_COLUMNS):
                raise BackcastInputError(
                    f"Table 5.A1.1's 'All retired workers' group spans {width} "
                    f"columns, not {len(TABLE_5A11_COLUMNS)}."
                )
            found = offset
        offset += width
    if found is None:
        raise BackcastInputError("Table 5.A1.1 has no 'All retired workers' columns.")
    columns = [
        _text(text)
        for text in re.findall(r"<th[^>]*>(.*?)</th>", head_rows[1], flags=re.S)
    ]
    if len(columns) != offset:
        raise BackcastInputError(
            f"Table 5.A1.1 names {len(columns)} columns under groups spanning {offset}."
        )
    if tuple(columns[found : found + len(TABLE_5A11_COLUMNS)]) != TABLE_5A11_COLUMNS:
        raise BackcastInputError(
            "Table 5.A1.1's 'All retired workers' columns are "
            f"{columns[found : found + len(TABLE_5A11_COLUMNS)]}, "
            f"not {list(TABLE_5A11_COLUMNS)}."
        )
    return found, offset


def retired_workers_by_age(
    data: bytes, december_year: int
) -> dict[str, tuple[int, float]]:
    """Table 5.A1.1, all retired workers: number and average monthly benefit.

    Returns ``label -> (number, average monthly benefit in dollars)`` for
    ``"Total"`` and each single age 62 to 89, from the "All retired workers"
    columns only, found by the table's two heading rows.
    """
    page = data.decode("utf-8")
    tables = re.findall(r"<table[^>]*>(.*?)</table>", page, flags=re.S)
    chosen = []
    for table in tables:
        caption = re.search(r"<caption>(.*?)</caption>", table, flags=re.S)
        if caption and _text(caption.group(1)).startswith("Table 5.A1.1 "):
            chosen.append((table, _text(caption.group(1))))
    if len(chosen) != 1:
        raise BackcastInputError(f"The page has {len(chosen)} Tables 5.A1.1, not one.")
    table, caption = chosen[0]
    if f"December {december_year}" not in caption:
        raise BackcastInputError(
            f"Table 5.A1.1 does not describe December {december_year}: {caption}."
        )
    start, width = _all_retired_workers_columns(table)
    wanted = {"Total", *(str(age) for age in SINGLE_AGES)}
    rows: dict[str, tuple[int, float]] = {}
    for body in re.findall(r"<tr[^>]*>(.*?)</tr>", table, flags=re.S):
        stub = re.search(r'<th[^>]*scope="row"[^>]*>(.*?)</th>', body, flags=re.S)
        if stub is None or _text(stub.group(1)) not in wanted:
            continue
        label = _text(stub.group(1))
        values = re.findall(r"<td[^>]*>(.*?)</td>", body, flags=re.S)
        if len(values) != width:
            raise BackcastInputError(
                f"Table 5.A1.1 row {label!r} has {len(values)} "
                f"value{'' if len(values) == 1 else 's'}; its heading spans {width}."
            )
        if label in rows:
            raise BackcastInputError(f"Table 5.A1.1 repeats row {label!r}.")
        rows[label] = (
            _count(_text(values[start]), f"Table 5.A1.1 {label} number"),
            _number(_text(values[start + 1]), f"Table 5.A1.1 {label} average"),
        )
    missing = sorted(wanted - set(rows))
    if missing:
        raise BackcastInputError(f"Table 5.A1.1 lacks rows {missing}.")
    return rows


def fixed_age_growth_table(
    captures: Mapping[str, Capture] | None = None,
) -> pd.DataFrame:
    """G against SSA's average-benefit growth by single age, both periods.

    One row per period and age 62 to 89: ``g`` (December basis),
    ``cola_only`` (the COLAs alone over the period), ``ssa`` (the ratio of
    Table 5.A1.1's averages) and ``log_gap`` = log(ssa / g).
    """
    captures = load_captures() if captures is None else _read_captures(captures)
    awi = awi_series(read_capture(AWI_CAPTURE, captures))
    cola = cola_series(read_capture(COLA_CAPTURE, captures))
    tables = {
        year: retired_workers_by_age(read_capture(name, captures), year)
        for year, name in SUPPLEMENT_CAPTURES.items()
    }
    rows = []
    for base_year, target_year in G_TEST_PERIODS:
        cola_only = math.prod(
            1 + cola[y] for y in range(base_year + 1, target_year + 1)
        )
        for age in SINGLE_AGES:
            g = fixed_age_growth(age, base_year, target_year, awi, cola)
            ssa = tables[target_year][str(age)][1] / tables[base_year][str(age)][1]
            rows.append(
                {
                    "period": f"{base_year}-{target_year}",
                    "age": age,
                    "g": g,
                    "cola_only": cola_only,
                    "ssa": ssa,
                    "log_gap": math.log(ssa / g),
                }
            )
    return pd.DataFrame(rows)


def fixed_age_growth_bands(table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Summarize :func:`fixed_age_growth_table` by age band and period.

    One row per period and band in :data:`G_AGE_BANDS`, then one for all ages
    (``band`` = ``"all"``): ``ages`` (how many), ``mean_gap`` (the mean of
    log(ssa / g)), ``mean_abs_gap``, ``mean_abs_cola_gap`` (the mean absolute
    log(ssa / cola_only)) and ``nearer_g`` (how many ages have SSA's growth
    nearer G than the COLAs alone, in log terms).
    """
    table = fixed_age_growth_table() if table is None else table
    gap = table["log_gap"]
    cola_gap = (table["ssa"] / table["cola_only"]).map(math.log)
    bands = [(f"{low}-{high}", low, high) for low, high in G_AGE_BANDS]
    bands.append(("all", min(SINGLE_AGES), max(SINGLE_AGES)))
    rows = []
    for period in table["period"].drop_duplicates():
        for band, low, high in bands:
            chosen = (table["period"] == period) & table["age"].between(low, high)
            rows.append(
                {
                    "period": period,
                    "band": band,
                    "ages": int(chosen.sum()),
                    "mean_gap": gap[chosen].mean(),
                    "mean_abs_gap": gap[chosen].abs().mean(),
                    "mean_abs_cola_gap": cola_gap[chosen].abs().mean(),
                    "nearer_g": int((gap[chosen].abs() < cola_gap[chosen].abs()).sum()),
                }
            )
    return pd.DataFrame(rows)
