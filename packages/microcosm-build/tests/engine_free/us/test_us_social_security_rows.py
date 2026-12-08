"""The two engine-free Social Security rows, on the committed SSA captures."""

from __future__ import annotations

import math

import pytest

from microcosm.build.us_runtime import social_security_rows as rows
from microcosm.build.us_runtime.static_aging_backcast import load_captures, read_capture
from microcosm.calibrate.backcast import BackcastInputError


def _points(value: float) -> float:
    return round(value * 100, 2)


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
