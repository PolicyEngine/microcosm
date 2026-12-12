"""The two engine-free Social Security rows, on the committed SSA captures."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from microcosm.build.us_runtime import social_security_rows as rows
from microcosm.build.us_runtime.static_aging_backcast import load_captures, read_capture
from microcosm.calibrate.backcast import BackcastInputError

DOC = (
    Path(__file__).resolve().parents[5]
    / "docs"
    / "static-aging-social-security-rows.md"
)


def _points(value: float) -> float:
    return round(value * 100, 2)


def _doc_rows() -> dict[str, list[list[str]]]:
    """The doc's markdown table rows, by first cell (a label can repeat)."""
    found: dict[str, list[list[str]]] = {}
    for line in DOC.read_text().splitlines():
        if line.startswith("| ") and not line.startswith("| ---"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            found.setdefault(cells[0], []).append(cells[1:])
    return found


@pytest.fixture(scope="module")
def g_table():
    return rows.fixed_age_growth_table()


def test_the_957_base_divides_out_the_engines_uniform_growth():
    count, average = rows.published_run_base()
    uniform_count, uniform_average = rows.PUBLISHED_2025["uniform"]
    population = 349_806_000 / 346_588_000
    per_capita = 1_575_309_000_000 / 1_454_424_000_000 / population
    assert uniform_count / count == pytest.approx(population, rel=1e-12)
    assert uniform_average / average == pytest.approx(per_capita, rel=1e-12)
    assert count == pytest.approx(51.903, abs=5e-4)
    assert average == pytest.approx(21_402.0, abs=0.05)


def test_the_957_row_reproduces_the_published_comparison():
    table = rows.published_run_row()
    expected = {
        "static_aging": (3.03, 5.12),
        "uniform": (0.93, 7.32),
        "ssa_december": (3.58, 4.86),
        "ssa_calendar_two_point": (3.43, 4.12),
    }
    for row, (count, average) in expected.items():
        assert _points(table.loc[row, "count_growth"]) == count
        assert _points(table.loc[row, "average_growth"]) == average
    # Gaps on the calendar basis: static aging is nearer the outturn on both.
    calendar_gaps = {
        "static_aging": (-0.39, 1.00),
        "uniform": (-2.50, 3.19),
    }
    for row, (count, average) in calendar_gaps.items():
        assert _points(table.loc[row, "count_gap_calendar_two_point"]) == count
        assert _points(table.loc[row, "average_gap_calendar_two_point"]) == average
    assert math.isnan(table.loc["ssa_december", "count_gap_december"])


def test_snapshots_read_the_retired_worker_row_of_the_named_month():
    captures = load_captures()
    read = {
        (year, month): rows.snapshot_retired_workers(
            read_capture(rows.snapshot_capture(year, month), captures), year, month
        )
        for year, month in ((2023, 12), (2024, 11), (2024, 12), (2025, 11), (2025, 12))
    }
    assert read == {
        (2023, 12): (50_148, 1_905.31),
        (2024, 11): (51_687, 1_925.46),
        (2024, 12): (51_773, 1_975.34),
        (2025, 11): (53_553, 2_013.32),
        (2025, 12): (53_625, 2_071.30),
    }
    with pytest.raises(BackcastInputError, match="does not describe December 2024"):
        rows.snapshot_retired_workers(
            read_capture(rows.snapshot_capture(2024, 11), captures), 2024, 12
        )


def test_the_new_captures_carry_their_archive_and_original_urls():
    captures = load_captures()
    names = [
        rows.snapshot_capture(2024, 11),
        rows.snapshot_capture(2025, 11),
        rows.AWI_CAPTURE,
        rows.COLA_CAPTURE,
        *rows.SUPPLEMENT_CAPTURES.values(),
    ]
    for name in names:
        capture = captures[name]
        assert capture.url.startswith("https://web.archive.org/web/")
        assert capture.url.endswith(capture.original_url)
        assert capture.original_url.startswith("https://www.ssa.gov/")


def test_the_cola_series_is_effective_for_december_of_its_year():
    cola = rows.cola_series(read_capture(rows.COLA_CAPTURE))
    # Anchors: the COLAs payable from January 2023, 2024 and 2025.
    assert (cola[2022], cola[2023], cola[2024]) == pytest.approx((0.087, 0.032, 0.025))
    # December 1999's COLA is effectively 2.5% (the page's footnote a).
    assert cola[1999] == pytest.approx(0.025)
    awi = rows.awi_series(read_capture(rows.AWI_CAPTURE))
    assert (awi[1951], awi[2023], awi[2024]) == (2_799.16, 66_621.80, 69_846.57)


def test_table_5a11_reads_all_retired_workers_by_single_age():
    captures = load_captures()
    tables = {
        year: rows.retired_workers_by_age(read_capture(name, captures), year)
        for year, name in rows.SUPPLEMENT_CAPTURES.items()
    }
    for table in tables.values():
        assert set(table) == {"Total", *(str(age) for age in rows.SINGLE_AGES)}
    assert tables[2014]["62"] == (772_836, 1_061.41)
    assert tables[2024]["62"] == (594_233, 1_341.61)
    # The December 2024 total agrees with that month's snapshot.
    total = tables[2024]["Total"]
    snapshot = rows.snapshot_retired_workers(
        read_capture(rows.snapshot_capture(2024, 12), captures), 2024, 12
    )
    assert total == (51_772_651, 1_975.34)
    assert round(total[0] / 1000) == snapshot[0]
    assert total[1] == snapshot[1]
    with pytest.raises(BackcastInputError, match="does not describe December 2019"):
        rows.retired_workers_by_age(
            read_capture(rows.SUPPLEMENT_CAPTURES[2024], captures), 2019
        )


def test_fixed_age_growth_on_both_bases():
    awi = rows.awi_series(read_capture(rows.AWI_CAPTURE))
    cola = rows.cola_series(read_capture(rows.COLA_CAPTURE))
    # A worker reaching 62 in the later year gets that December's COLA on the
    # December basis and none on the January basis.
    december = rows.fixed_age_growth(62, 2019, 2024, awi, cola)
    january = rows.fixed_age_growth(62, 2019, 2024, awi, cola, basis="january")
    assert december == pytest.approx(
        awi[2022] / awi[2017] * (1 + cola[2024]) / (1 + cola[2019])
    )
    assert january == pytest.approx(awi[2022] / awi[2017])
    # On the January basis, the COLAs alone from 2019 to 2024 are 1.2227.
    only = math.prod(1 + cola[year] for year in range(2019, 2024))
    assert round(only, 4) == 1.2227
    spread = [
        rows.fixed_age_growth(age, 2019, 2024, awi, cola, basis="january")
        for age in range(62, 91)
    ]
    assert (round(min(spread), 4), round(max(spread), 4)) == (1.2197, 1.4136)
    ages = list(range(62, 91))
    assert ages[spread.index(min(spread))] == 73
    assert ages[spread.index(max(spread))] == 84
    with pytest.raises(BackcastInputError, match="Unknown basis"):
        rows.fixed_age_growth(62, 2019, 2024, awi, cola, basis="june")
    with pytest.raises(BackcastInputError, match="No average wage index"):
        rows.fixed_age_growth(62, 2019, 2030, awi, cola)


def test_the_g_table_compares_g_with_ssa_by_single_age():
    table = rows.fixed_age_growth_table()
    assert len(table) == 2 * len(rows.SINGLE_AGES)
    assert set(table["period"]) == {"2014-2019", "2019-2024"}
    row = table[(table.period == "2019-2024") & (table.age == 83)].iloc[0]
    assert round(row.g, 4) == 1.4016
    assert round(row.ssa, 4) == 1.4020
    assert round(row.cola_only, 4) == 1.2335
    assert row.log_gap == pytest.approx(math.log(row.ssa / row.g))
    # The table carries only the all-retired-worker averages: no sex split.
    assert not {"men", "women", "sex"} & set(table.columns)


#: microcosm#957's published retirement totals in billions of dollars (its body's CSV,
#: ``ss_retirement_b``) for the years after 2025, by method.
PUBLISHED_LATER_TOTALS = {
    ("uniform", 2030): 1590.7383369903478,
    ("static_aging", 2030): 1590.738335781819,
    ("uniform", 2035): 2010.101329765727,
    ("static_aging", 2035): 2010.1013301105447,
}


def test_both_957_methods_reach_the_same_retirement_total():
    # The average follows the total: both methods reach the same 2025 total.
    totals = {
        method: count * average  # millions of dollars
        for method, (count, average) in rows.PUBLISHED_2025.items()
    }
    assert totals["static_aging"] == pytest.approx(totals["uniform"], rel=1e-8)
    assert round(totals["static_aging"] / 1000, 3) == 1_203.160
    cbo = rows.ENGINE_CBO_SOCIAL_SECURITY
    assert round(100 * (cbo[2025] / cbo[2024] - 1), 2) == 8.31
    # The 2025 uniform figures define the inferred base, so they cannot test
    # it; microcosm#957's later totals, under both methods, are the base grown by the
    # same series, which checks the inference.
    base_count, base_average = rows.published_run_base()
    base_total = base_count * base_average / 1000  # billions of dollars
    assert round(base_total, 3) == 1_110.833
    for (_method, year), total in PUBLISHED_LATER_TOTALS.items():
        assert total == pytest.approx(base_total * cbo[year] / cbo[2024], rel=2e-9)


def _table_5a11(groups, *, columns=None, cells=None) -> bytes:
    """A minimal Table 5.A1.1 page; group k's cells read 1,000(k+1) and 100.5(k+1)."""
    spanners = "".join(
        f'<th colspan="2" class="spanner" scope="colgroup">{group}</th>'
        for group in groups
    )
    if columns is None:
        columns = list(rows.TABLE_5A11_COLUMNS) * len(groups)
    names = "".join(f'<th scope="col">{column}</th>' for column in columns)
    values = [
        value
        for k in range(len(groups))
        for value in (f"{1_000 * (k + 1):,}", f"{100.5 * (k + 1):.2f}")
    ]
    tds = "".join(f"<td>{value}</td>" for value in values[:cells])
    body = "".join(
        f'<tr><th scope="row">{label}</th>{tds}</tr>'
        for label in ["Total", *(str(age) for age in rows.SINGLE_AGES)]
    )
    return (
        "<table><caption>Table 5.A1.1 Retired-worker beneficiaries, by age and "
        "sex, December 2024</caption><thead><tr>"
        '<th rowspan="2" class="stubHeading" scope="colgroup">Age</th>'
        f"{spanners}</tr><tr>{names}</tr></thead><tbody>{body}</tbody></table>"
    ).encode()


def test_table_5a11_reads_the_columns_under_its_all_retired_workers_heading():
    first = _table_5a11(("All retired workers", "Men", "Women"))
    assert rows.retired_workers_by_age(first, 2024)["Total"] == (1_000, 100.5)
    # The group's place comes from the heading rows, not a fixed offset.
    second = _table_5a11(("Men", "All retired workers", "Women"))
    assert rows.retired_workers_by_age(second, 2024)["62"] == (2_000, 201.0)
    refused = {
        "no 'All retired workers' columns": _table_5a11(("Men", "Women")),
        "two 'All retired workers' groups": _table_5a11(
            ("All retired workers", "All retired workers")
        ),
        "has 5 values; its heading spans 6": _table_5a11(
            ("All retired workers", "Men", "Women"), cells=5
        ),
        "names 5 columns under groups spanning 6": _table_5a11(
            ("All retired workers", "Men", "Women"),
            columns=list(rows.TABLE_5A11_COLUMNS) * 2 + ["Number"],
        ),
        "'All retired workers' columns are": _table_5a11(
            ("All retired workers", "Men"),
            columns=list(reversed(rows.TABLE_5A11_COLUMNS)) * 2,
        ),
    }
    for message, page in refused.items():
        with pytest.raises(BackcastInputError, match=message):
            rows.retired_workers_by_age(page, 2024)


def test_the_doc_tables_match_the_module(g_table):
    doc = _doc_rows()
    # Headings name the columns the cells below are checked against.
    assert doc["2024 to 2025, retired workers"] == [["Count growth", "Average growth"]]
    assert doc["Method"] == [
        ["Count, December", "Average, December", "Count, calendar", "Average, calendar"]
    ]
    assert doc["Age"] == [
        ["G, 2014 to 2019", "SSA, 2014 to 2019", "G, 2019 to 2024", "SSA, 2019 to 2024"]
    ]
    assert doc["Ages"] == [
        ["2014 to 2019: mean gap", "Nearer G", "2019 to 2024: mean gap", "Nearer G"]
    ]
    assert {label for label in doc if label.isdigit()} == {
        str(age) for age in rows.SINGLE_AGES
    }
    run = rows.published_run_row()
    growth_rows = {
        "Static aging (microcosm#957)": "static_aging",
        "Uniform extension (microcosm#957)": "uniform",
        "SSA, December to December": "ssa_december",
        "SSA, calendar year (two-point approximation)": "ssa_calendar_two_point",
    }
    for label, row in growth_rows.items():
        assert doc[label] == [
            [
                f"{100 * run.loc[row, 'count_growth']:+.2f}%",
                f"{100 * run.loc[row, 'average_growth']:+.2f}%",
            ]
        ]
    for label, row in {
        "Static aging": "static_aging",
        "Uniform extension": "uniform",
    }.items():
        assert doc[label] == [
            [
                f"{100 * run.loc[row, f'{metric}_gap_{basis}']:+.2f}"
                for basis in ("december", "calendar_two_point")
                for metric in ("count", "average")
            ]
        ]
    by_age = g_table.set_index(["period", "age"])
    for age in rows.SINGLE_AGES:
        assert doc[str(age)] == [
            [
                f"{by_age.loc[(period, age), column]:.3f}"
                for period in ("2014-2019", "2019-2024")
                for column in ("g", "ssa")
            ]
        ]
    cola_only = [
        f"{by_age.loc[(period, 62), 'cola_only']:.3f}"
        for period in ("2014-2019", "2019-2024")
    ]
    assert doc["COLAs only"] == [[cola_only[0], "", cola_only[1], ""]]
    bands = rows.fixed_age_growth_bands(g_table).set_index(["period", "band"])
    for low, high in rows.G_AGE_BANDS:
        cells = []
        for period in ("2014-2019", "2019-2024"):
            band = bands.loc[(period, f"{low}-{high}")]
            cells += [
                f"{100 * band.mean_gap:+.1f}",
                f"{int(band.nearer_g)} of {int(band.ages)}",
            ]
        assert doc[f"{low} to {high}"] == [cells]
    cells = []
    for period in ("2014-2019", "2019-2024"):
        band = bands.loc[(period, "all")]
        cells += [
            f"{100 * band.mean_abs_gap:.1f} (COLAs only: {100 * band.mean_abs_cola_gap:.1f})",
            f"{int(band.nearer_g)} of {int(band.ages)}",
        ]
    assert doc["All, mean absolute gap"] == [cells]


def test_the_per_age_statements_about_g_hold(g_table):
    gap = {(row.period, row.age): 100 * row.log_gap for row in g_table.itertuples()}
    early, late = "2014-2019", "2019-2024"

    def spread(period, ages):
        values = [gap[(period, age)] for age in ages]
        return round(min(values), 1), round(max(values), 1)

    assert spread(early, range(62, 66)) == (-7.3, -1.6)
    assert spread(late, range(62, 66)) == (-7.8, -6.2)
    assert (round(gap[(early, 66)], 1), round(gap[(late, 66)], 1)) == (0.7, -10.3)
    assert all(
        abs(gap[(period, age)]) < 1.8
        for period in (early, late)
        for age in range(67, 70)
    )
    assert spread(early, range(70, 78)) == (1.9, 4.3)
    assert spread(late, range(70, 78)) == (3.1, 5.4)
    assert all(abs(gap[(early, age)]) < 1.5 for age in range(78, 90))
    assert spread(late, range(78, 83)) == (2.4, 4.7)
    assert all(abs(gap[(late, age)]) < 1.5 for age in range(83, 90))
    # Both G and SSA's growth peak inside 83 to 85 from 2019 to 2024.
    later = g_table[g_table.period == late].set_index("age")
    assert later.g.idxmax() in range(83, 86)
    assert later.ssa.idxmax() in range(83, 86)


def test_published_values_are_read_as_written():
    """The round-17 review's fourth finding, for this module's parsers. A
    value was read through a float, so a long decimal below a float's normal
    range rounded (two of them to one value), and a count through a float
    and then truncated. A value is now read as the decimal it writes and a
    count from its digits."""
    tiny = "0." + "0" * 323 + "3"
    with pytest.raises(BackcastInputError, match="does not hold to one part"):
        rows._number(tiny, "A value")
    assert rows._number("2,072.5", "A value") == 2072.5
    with pytest.raises(BackcastInputError, match="not a whole number"):
        rows._count("53,841.7", "A count")
    assert rows._count("53,841", "A count") == 53_841


def test_snapshots_and_digits_are_read_as_written():
    """The round-18 verify pass's contract-13 and contract-14. A snapshot
    was read for month 0, which matches any caption for the year, and a
    number's commas were dropped wherever they stood. A month is now an
    integer from 1 to 12, and digits are read only as grouped in threes or
    not grouped."""
    for year, month in ((2024, 0), (2024, 13), (2024, True), (2024.0, 11), (2024, -1)):
        with pytest.raises(BackcastInputError, match="a month from 1 to 12"):
            rows.snapshot_retired_workers(b"", year, month)

    class Year(int):
        pass

    with pytest.raises(BackcastInputError, match=r"not 2024 \(a Year\) and 11"):
        rows.snapshot_retired_workers(b"", Year(2024), 11)
    assert rows._number("1,234.5", "x") == 1234.5
    assert rows._count("1,234", "x") == 1234
    for text in ("1,2345", "12,34", ",123"):
        with pytest.raises(BackcastInputError, match="not a number"):
            rows._number(text, "x")
        with pytest.raises(BackcastInputError, match="not a whole number"):
            rows._count(text, "x")
