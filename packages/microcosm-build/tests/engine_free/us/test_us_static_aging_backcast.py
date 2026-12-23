"""The US scorecard for the static-aging backcast harness.

Captures are checked against their committed digests and parsed values
against figures transcribed from the publications. The command line runs end
to end on a small synthetic US base H5; nothing here reads a release file or
runs the engine.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import io
import json
import shutil
import subprocess
import textwrap
from dataclasses import replace
from datetime import date
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import static_aging_backcast as us
from microcosm.build.us_runtime.population_structure_holdout import (
    SSA_SNAPSHOT_2024_12_TABLE_2_BY_COMPONENT,
    SSA_SNAPSHOT_2024_12_TABLE_2_TOTAL,
)
from microcosm.calibrate.backcast import (
    AMOUNT,
    COUNT,
    DEMOGRAPHICS_INPUT,
    HELD_OUT,
    MIXED,
    OUTTURN,
    POPULATION_INPUT,
    PROJECTION,
    TARGETED,
    ActualSet,
    BackcastInputError,
    Filter,
    Quantity,
    _selected_cells,
)
from microcosm.calibrate.static_aging import SeriesProjection
from microcosm.frame.materialize import put_frame_table

CAPTURE_ROOT = files(us.CAPTURE_PACKAGE).joinpath(us.CAPTURE_DIRECTORY)


# --------------------------------------------------------------------------
# Captures and parsers
# --------------------------------------------------------------------------


def test_every_capture_matches_its_digest_and_nothing_is_unlisted():
    captures = us.load_captures()
    on_disk = {
        entry.name for entry in CAPTURE_ROOT.iterdir() if entry.name != "captures.json"
    }
    assert on_disk == set(captures)
    for name, capture in captures.items():
        data = CAPTURE_ROOT.joinpath(name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == capture.sha256, name
        assert capture.url.startswith("https://")
        assert capture.retrieved in ("2026-12-07", "2026-12-08")
        assert us.read_capture(name, captures) == data


def test_a_capture_with_another_digest_is_refused():
    captures = us.load_captures()
    capture = captures[us.CENSUS_CAPTURE]
    tampered = {
        **captures,
        us.CENSUS_CAPTURE: type(capture)(**{**capture.__dict__, "sha256": "0" * 64}),
    }
    with pytest.raises(BackcastInputError, match="not the manifest's"):
        us.read_capture(us.CENSUS_CAPTURE, tampered)
    with pytest.raises(BackcastInputError, match="No committed capture"):
        us.read_capture("absent.csv", captures)


def test_cbo_renderings_name_a_listed_pdf_and_match_it():
    captures = us.load_captures()
    renderings = [c for c in captures.values() if c.rendered_from]
    assert {c.rendered_from for c in renderings} == {
        us.CBO_OASI_CAPTURE,
        us.CBO_DI_CAPTURE,
    }
    for rendering in renderings:
        pdf = captures[rendering.rendered_from]
        assert rendering.name == pdf.name.removesuffix(".pdf") + ".layout.txt"
        assert rendering.url == pdf.url
        assert pdf.original_url.startswith("https://www.cbo.gov/system/files/2026-02/")
    rendering_name = us.CBO_OASI_CAPTURE.removesuffix(".pdf") + ".layout.txt"
    unrendered = {k: v for k, v in captures.items() if k != rendering_name}
    with pytest.raises(BackcastInputError, match="No committed rendering"):
        us._cbo_rendering(us.CBO_OASI_CAPTURE, unrendered)
    # Re-render where the recorded poppler version is installed.
    pdftotext = shutil.which("pdftotext")
    if pdftotext is None:
        pytest.skip("pdftotext is not installed")
    version = subprocess.run(
        [pdftotext, "-v"], capture_output=True, text=True, check=False
    ).stderr.split("\n")[0]
    if (
        f"version {renderings[0].renderer.split('poppler ')[1].rstrip(')')}"
        not in version
    ):
        pytest.skip(f"pdftotext here is {version!r}, not the recorded renderer")
    for rendering in renderings:
        pdf = CAPTURE_ROOT.joinpath(rendering.rendered_from)
        rendered = subprocess.run(
            [pdftotext, "-layout", str(pdf), "-"], capture_output=True, check=True
        ).stdout
        assert hashlib.sha256(rendered).hexdigest() == rendering.sha256


def test_cbo_baseline_tables_parse_to_the_published_rows():
    captures = us.load_captures()
    oasi, _ = us._cbo_rendering(us.CBO_OASI_CAPTURE, captures)
    di, _ = us._cbo_rendering(us.CBO_DI_CAPTURE, captures)
    table = us.cbo_beneficiaries(oasi, di)
    # 51308: retired workers 53,841 thousand at $2,072 in December 2025;
    # 51307: all disabled workers 7,178 thousand at $1,634.
    assert table["social_security_retirement"][2025] == (53_841_000, 53_841_000 * 2_072)
    assert table["social_security_disability"][2025] == (7_178_000, 7_178_000 * 1_634)
    retired_2029 = table["social_security_retirement"][2029]
    assert retired_2029 == (59_488_000, 59_488_000 * 2_392)
    # Dependents: OASI wives and husbands and children of retired workers, DI
    # spouses and children.
    assert table["social_security_dependents"][2025] == (
        (2_120 + 711 + 84 + 983) * 1_000,
        (2_120 * 967 + 711 * 953 + 84 * 445 + 983 * 527) * 1_000,
    )
    # Parents of deceased workers are "fewer than 500 people" from 2033, so the
    # survivors type stops at 2032.
    assert max(table["social_security_survivors"]) == 2032
    assert max(table["social_security_retirement"]) == 2036
    assert "total" not in table
    # The all-types total is the two published Total Beneficiaries rows,
    # through 2036: OASI 62,461 plus DI 8,245 thousand in 2025.
    totals = us.cbo_total_beneficiaries(oasi, di)
    assert totals[2025] == 70_706_000
    assert {year: totals[year] for year in range(2033, 2037)} == {
        2033: 80_530_000,
        2034: 81_271_000,
        2035: 81_943_000,
        2036: 82_542_000,
    }
    assert sorted(totals) == list(range(2025, 2037))
    outlays = us.cbo_di_benefit_outlays(di)
    assert outlays[2025] == pytest.approx(141.9 + 15.5)
    assert outlays[2029] == pytest.approx(166.0 + 18.5)
    # A total that disagrees with its rows is refused.
    with pytest.raises(BackcastInputError, match="sum to"):
        us.cbo_beneficiaries(oasi.replace("62,461", "62,961", 1), di)
    with pytest.raises(BackcastInputError, match="sections"):
        us.cbo_beneficiaries(oasi, di.replace("Beneficiaries on December 31", "X"))


def test_cbo_stands_in_only_where_ssa_has_no_december_outturn():
    covered = us.us_actuals([2024, 2025])
    assert covered.years("ssa_retirement") == (2024, 2025)
    assert covered.years("cbo_retirement") == ()
    projected = us.us_actuals([2025, 2029])
    assert projected.years("ssa_retirement") == (2025,)
    # Both years of a growth come from CBO, one series, even though SSA has
    # an outturn for 2025.
    assert projected.years("cbo_retirement") == (2025, 2029)
    retired = projected.get("cbo_retirement", 2029)
    assert retired.series == us.CBO_BASELINE_SERIES
    assert retired.kind == PROJECTION
    assert projected.get("ssa_retirement", 2025).kind == OUTTURN
    assert retired.period == "december"
    assert not retired.level_comparable
    assert "not an outturn" in retired.note
    assert retired.values[COUNT] == 59_488_000
    assert retired.values[AMOUNT] == 12 * 59_488_000 * 2_392
    assert retired.source.sha256 == us.load_captures()[us.CBO_OASI_CAPTURE].sha256
    assert "rendering cbo_51308-2026-02-socialsecurity.layout.txt" in (
        retired.source.locator
    )
    everyone = projected.get("cbo_beneficiaries", 2029)
    assert everyone.kind == PROJECTION
    assert everyone.values == {COUNT: 67_929_000 + 8_470_000}
    # Read from both tables: the OASI table is the source, the DI table is
    # cited in the locator with its digest.
    assert everyone.source.sha256 == us.load_captures()[us.CBO_OASI_CAPTURE].sha256
    di_capture = us.load_captures()[us.CBO_DI_CAPTURE]
    assert "also DI table" in everyone.source.locator
    assert di_capture.sha256 in everyone.source.locator


def test_snapshot_2024_matches_the_holdout_constants():
    """Two transcriptions of one table: the parser's and the holdout's."""
    rows = us.ssa_snapshot_table_2(
        us.read_capture("ssa_stat_snapshot_2024-12.html"), 2024
    )
    assert rows["total"][0] == SSA_SNAPSHOT_2024_12_TABLE_2_TOTAL
    for labels in SSA_SNAPSHOT_2024_12_TABLE_2_BY_COMPONENT.values():
        assert {label: rows[label][0] for label in labels} == dict(labels)
    # One grouping of the snapshot's rows into Social Security types.
    assert {
        column: set(labels) for column, labels in us.SSA_COMPONENT_ROWS.items()
    } == {
        column: set(labels)
        for column, labels in SSA_SNAPSHOT_2024_12_TABLE_2_BY_COMPONENT.items()
    }
    # Monthly benefits, millions of dollars (Table 2, December 2024).
    assert rows["total"][1] == 125_578
    assert rows["retired_workers"][1] == 102_268


def test_parsed_values_match_the_publications():
    payments = us.ssa_benefit_payments(us.read_capture(us.SSA_BENEFIT_PAYMENTS_CAPTURE))
    assert {year: payments[year] for year in (2022, 2023, 2024, 2025)} == {
        2022: 1_231_707,
        2023: 1_379_268,
        2024: 1_471_373,
        2025: 1_596_519,
    }
    snap = us.fns_snap_summary(us.read_capture("fns_snap_FY24.xlsx"), 2024)
    assert snap == pytest.approx(
        {
            "households": 22_209_610.0833,
            "persons": 41_709_123.0833,
            "benefits": 93_475_887_992,
        }
    )
    population = us.census_population(us.read_capture(us.CENSUS_CAPTURE))
    assert us.census_population_totals(population)[2024] == 340_003_797
    demographics = us.census_demographics(population)
    assert demographics.cells == (us.AGE_CELL_COLUMN, "is_female")
    assert demographics.years == (2020, 2021, 2022, 2023, 2024, 2025)
    ages = set(demographics.counts[us.AGE_CELL_COLUMN])
    assert ages == set(range(80)) | {80, 85}
    by_year = demographics.counts.groupby("year")["count"].sum()
    assert by_year[2024] == 340_003_797


def test_parsers_refuse_a_file_for_another_year():
    with pytest.raises(BackcastInputError, match="December 2023"):
        us.ssa_snapshot_table_2(us.read_capture("ssa_stat_snapshot_2024-12.html"), 2023)
    with pytest.raises(BackcastInputError, match="fiscal year 2023"):
        us.fns_snap_summary(us.read_capture("fns_snap_FY24.xlsx"), 2023)


def test_actuals_carry_provenance_and_leave_out_uncovered_years():
    actuals = us.us_actuals([2019, 2024])
    assert actuals.years("ssa_retirement") == (2024,)
    assert actuals.years("census_population_total") == (2024,)
    assert actuals.years("ssa_oasdi_benefit_payments") == (2019, 2024)
    retirement = actuals.get("ssa_retirement", 2024)
    assert retirement.period == "december"
    assert not retirement.level_comparable
    assert retirement.values[COUNT] == 51_773_000
    assert retirement.values[AMOUNT] == 12 * 102_268e6
    assert (
        retirement.source.sha256
        == us.load_captures()["ssa_stat_snapshot_2024-12.html"].sha256
    )
    assert retirement.series == us.SSA_SNAPSHOT_SERIES
    assert (
        actuals.get("ssa_oasdi_benefit_payments", 2024).series == us.SSA_PAYMENTS_SERIES
    )
    assert actuals.get("census_population_total", 2024).series == us.CENSUS_SERIES
    # Social Security is scored like for like: totals on SSA's calendar-year
    # payments, counts and averages on SSA's December stocks. No row compares
    # a calendar-year total with fiscal-year outlays.
    social_security = [q.name for q in us.US_QUANTITIES if q.family == "ssa"]
    assert {actuals.get(name, 2024).period for name in social_security} == {
        "december",
        "calendar_year",
    }
    assert {q.family for q in us.US_QUANTITIES} == {
        "census",
        "ssa",
        "cbo",
        "fns",
        "soi",
    }
    households = actuals.get("fns_snap_households", 2024)
    assert households.period == "fiscal_year"
    assert households.series == us.FNS_SNAP_SERIES
    assert "archive member FY24.xlsx" in households.source.locator
    with pytest.raises(BackcastInputError, match="No actual"):
        actuals.get("ssa_retirement", 2019)


# --------------------------------------------------------------------------
# Chronicle SOI references
# --------------------------------------------------------------------------


def _soi_row(year: int, measure: str, value: float, key: str) -> dict:
    """The fields the resolver reads, in the shape of Chronicle's own v5
    fixture rows (``chronicle/fixtures/consumer_facts.jsonl`` at the pinned
    commit, SOI Table 1.1)."""
    return {
        "schema_version": "chronicle.consumer_fact.v5",
        "aggregate_fact_key": key,
        "layout": {
            "measure_id": measure,
            "record_set_id": f"irs_soi.ty{year}.table_1_4",
            "source_row_id": "all",
        },
        "period": {"type": "tax_year", "value": year},
        "value": value,
    }


def _write_facts(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_soi_actuals_come_from_pinned_chronicle_facts(tmp_path):
    rows = [
        _soi_row(2022, "wages_salaries_returns", 1.30e8, "k1"),
        _soi_row(2022, "wages_salaries_amount", 1.01e13, "k2"),
        _soi_row(2023, "wages_salaries_returns", 1.31e8, "k3"),
        _soi_row(2023, "wages_salaries_amount", 1.06e13, "k4"),
        _soi_row(2023, "net_capital_gains_amount", 9.9e11, "k5"),
        {
            **_soi_row(2023, "wages_salaries_amount", 5.0, "k6"),
            "layout": {
                "measure_id": "wages_salaries_amount",
                "record_set_id": "irs_soi.ty2023.table_1_4",
                "source_row_id": "1_to_5k",
            },
        },
    ]
    path = tmp_path / "consumer_facts.jsonl"
    digest = _write_facts(path, rows)
    actuals = us.chronicle_soi_actuals(
        path, years=(2022, 2023, 2024), expected_sha256=digest
    )
    assert [a.year for a in actuals] == [2022, 2023]
    latest = actuals[1]
    assert latest.quantity == "soi_wages"
    assert latest.period == "tax_year"
    assert latest.series == us.SOI_WAGES_SERIES
    assert dict(latest.values)[COUNT] == 1.31e8
    assert dict(latest.values)[AMOUNT] == 1.06e13
    assert latest.source.sha256 == digest
    assert "k3, k4" in latest.source.locator
    assert date.fromisoformat(latest.source.retrieved)
    with pytest.raises(BackcastInputError, match="not the pinned"):
        us.chronicle_soi_actuals(path, years=(2022,))
    with pytest.raises(BackcastInputError, match=r"carry tax years \[2022, 2023\]"):
        us.chronicle_soi_actuals(path, years=(2024, 2025), expected_sha256=digest)


def test_soi_actuals_refuse_duplicate_or_half_rows(tmp_path):
    path = tmp_path / "consumer_facts.jsonl"
    duplicate = _write_facts(
        path,
        [
            _soi_row(2022, "wages_salaries_returns", 1.0, "a"),
            _soi_row(2022, "wages_salaries_returns", 2.0, "b"),
        ],
    )
    with pytest.raises(BackcastInputError, match="two SOI"):
        us.chronicle_soi_actuals(path, years=(2022,), expected_sha256=duplicate)
    half = _write_facts(path, [_soi_row(2022, "wages_salaries_returns", 1.0, "a")])
    with pytest.raises(BackcastInputError, match="lack Table 1.4 measures"):
        us.chronicle_soi_actuals(path, years=(2022,), expected_sha256=half)
    old = _write_facts(
        path,
        [
            {**_soi_row(2022, measure, 1.0, measure), "schema_version": "v4"}
            for measure in us.SOI_WAGE_MEASURES
        ],
    )
    with pytest.raises(BackcastInputError, match="not the pin's"):
        us.chronicle_soi_actuals(path, years=(2022,), expected_sha256=old)


# --------------------------------------------------------------------------
# Base frame, methods and command line
# --------------------------------------------------------------------------

BASE, TARGET = 2023, 2024


def _write_base(
    path: Path,
    *,
    year: int = BASE,
    extra_weight: bool = False,
    snap: float = 4_000.0,
    weights: np.ndarray | None = None,
) -> None:
    """A small US base: one person per unit. Ages mix CPS coding (80, 85) with
    single years inside the pooled cells (82, 90), which only the age cells
    place."""
    rng = np.random.default_rng(0)
    n = 120
    ids = np.arange(n, dtype="int64")
    age = rng.choice([5, 30, 50, 70, 80, 82, 85, 90], size=n)
    old = age >= 65
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": ids,
            "person_tax_unit_id": ids,
            "person_spm_unit_id": ids,
            "person_family_id": ids,
            "person_marital_unit_id": ids,
            "age": age,
            "is_female": rng.random(n) < 0.5,
            "social_security_retirement": np.where(
                old & (rng.random(n) < 0.8), 20_000.0, 0.0
            ),
            "social_security_disability": np.where(
                ~old & (age > 18) & (rng.random(n) < 0.1), 15_000.0, 0.0
            ),
            "social_security_survivors": np.where(
                old & (rng.random(n) < 0.1), 18_000.0, 0.0
            ),
            "social_security_dependents": np.where(rng.random(n) < 0.05, 9_000.0, 0.0),
        }
    )
    tables = {"person": person}
    for entity in ("household", "tax_unit", "spm_unit", "family", "marital_unit"):
        tables[entity] = pd.DataFrame({f"{entity}_id": ids})
    tables["household"]["household_weight"] = (
        rng.uniform(1e6, 3e6, n) if weights is None else weights
    )
    tables["spm_unit"]["snap"] = np.where(rng.random(n) < 0.15, snap, 0.0)
    if extra_weight:
        tables["person"]["person_weight"] = 1.0
    with pd.HDFStore(path, "w") as store:
        for entity, table in tables.items():
            put_frame_table(
                store, entity, table, preferred_format="table", data_columns=True
            )
        store.put("_time_period", pd.Series([year]), format="table")


def _write_series(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "source": "synthetic: SSA OACT calendar-year payments",
                "totals": {"oasdi": {"2023": 1.379268e12, "2024": 1.471373e12}},
                "column_series": {c: "oasdi" for c in us.SOCIAL_SECURITY_COLUMNS},
                "series_ids": {"oasdi": us.SSA_PAYMENTS_SERIES},
            }
        )
    )


@pytest.fixture(scope="module")
def cli_report(tmp_path_factory):
    root = tmp_path_factory.mktemp("backcast")
    _write_base(root / "base.h5")
    _write_series(root / "series.json")
    status = us.main(
        [
            "--base-h5",
            str(root / "base.h5"),
            "--base-year",
            str(BASE),
            "--target-year",
            str(TARGET),
            "--vintage",
            "realized",
            "--series",
            str(root / "series.json"),
            "--static-aging-variant",
            'chi_square:l2_basis="chi_square",l2_lambda=0.01,epochs=50',
            "--output-dir",
            str(root / "report"),
        ]
    )
    assert status == 0
    report = json.loads((root / "report" / "backcast.json").read_text())
    markdown = (root / "report" / "backcast.md").read_text()
    return root, report, markdown


def _rows(report, method, quantity, metric):
    found = [
        r
        for r in report["rows"]
        if (r["method"], r["quantity"], r["metric"]) == (method, quantity, metric)
    ]
    assert len(found) == 1
    return found[0]


def test_cli_scores_every_method_and_lists_skipped_quantities(cli_report):
    root, report, markdown = cli_report
    assert report["kind"] == "static_aging_backcast"
    assert report["vintage"] == "realized"
    assert {r["method"] for r in report["rows"]} == {
        "uniform_per_capita",
        "uniform_aggregate",
        "static_aging",
        "chi_square",
    }
    covered = (
        "SSA's December snapshots cover both years; CBO's projections stand in "
        "only where they do not"
    )
    assert report["skipped_quantities"] == [
        *(
            {"quantity": f"cbo_{kind}", "reason": covered}
            for kind in (
                "retirement",
                "disability",
                "survivors",
                "dependents",
                "beneficiaries",
            )
        ),
        {
            "quantity": "soi_wages",
            "reason": "the base frame has no column 'employment_income_before_lsr'",
        },
    ]
    digest = hashlib.sha256((root / "base.h5").read_bytes()).hexdigest()
    assert report["base"] == {
        "path": str(root / "base.h5"),
        "sha256": digest,
        "year": BASE,
    }
    captures = us.load_captures()
    assert set(report["captures"]) == set(captures)
    # An archived capture reports the publisher's URL, and the archive's beside it.
    oasi = captures[us.CBO_OASI_CAPTURE]
    assert oasi.original_url
    assert report["captures"][us.CBO_OASI_CAPTURE]["url"] == oasi.original_url
    assert report["captures"][us.CBO_OASI_CAPTURE]["archive_url"] == oasi.url
    assert "## Quantities not scored" in markdown
    assert "`soi_wages`" in markdown
    assert report["input_series"] == {
        "demographics": us.CENSUS_SERIES,
        "population": us.CENSUS_SERIES,
        "totals": {"oasdi": us.SSA_PAYMENTS_SERIES},
        "total_columns": {"oasdi": sorted(us.SOCIAL_SECURITY_COLUMNS)},
        "indices": [],
        "projected": [],
    }


def test_cli_roles_follow_what_each_method_fits(cli_report):
    _, report, _ = cli_report
    # Static aging fits Census cells, and every Census quantity sums several
    # of them, so each is held out with its constituent cells fitted: the sum
    # grows by the frame's base composition, the published total by Census's.
    # Uniform growth fits only the total.
    for quantity in ("census_population_65_plus_female", "census_population_total"):
        row = _rows(report, "static_aging", quantity, COUNT)
        assert row["role"] == HELD_OUT
        assert row["constituents_fitted"] is True
        assert row["actual_kind"] == OUTTURN
    assert (
        _rows(report, "uniform_per_capita", "census_population_65_plus_female", COUNT)[
            "role"
        ]
        == HELD_OUT
    )
    total = _rows(report, "uniform_per_capita", "census_population_total", COUNT)
    assert total["role"] == TARGETED
    assert total["constituents_fitted"] is False
    assert total["growth_ratio"] == pytest.approx(1.0)
    # Every Social Security column follows SSA's calendar-year payments. The
    # sum of all four, scored against those payments, is fitted under
    # per-capita growth and static aging. Each type's amount only inherits
    # the total's growth, so it stays held out.
    for method in ("uniform_per_capita", "static_aging"):
        payments = _rows(report, method, "ssa_oasdi_benefit_payments", AMOUNT)
        assert payments["role"] == TARGETED
        assert payments["series"] == us.SSA_PAYMENTS_SERIES
        for metric in (COUNT, AMOUNT):
            assert _rows(report, method, "ssa_retirement", metric)["role"] == HELD_OUT
    assert (
        _rows(report, "uniform_aggregate", "ssa_oasdi_benefit_payments", AMOUNT)["role"]
        == HELD_OUT
    )
    # SNAP has no series in this run, so its amounts are held out everywhere.
    assert _rows(report, "static_aging", "fns_snap_households", AMOUNT)["role"] == (
        HELD_OUT
    )


def test_cli_scores_growth_against_the_captured_actuals(cli_report):
    _, report, _ = cli_report
    row = _rows(report, "uniform_per_capita", "ssa_beneficiaries", COUNT)
    assert row["actual_base"] == 67_077_000
    assert row["actual"] == 68_456_000
    assert row["actual_growth"] == pytest.approx(68_456 / 67_077)
    assert row["period"] == "december"
    assert row["level_comparable"] is False
    payments = _rows(report, "uniform_aggregate", "ssa_oasdi_benefit_payments", AMOUNT)
    assert payments["actual_growth"] == pytest.approx(1_471_373 / 1_379_268)
    # Aggregate growth multiplies population growth into every amount.
    population = 340_003_797 / 336_755_052
    assert payments["predicted_growth"] == pytest.approx(
        population * 1_471_373 / 1_379_268
    )


def test_cli_refuses_explicit_quantities_it_cannot_score(tmp_path):
    _write_base(tmp_path / "base.h5")
    with pytest.raises(BackcastInputError, match="employment_income_before_lsr"):
        us.main(
            [
                "--base-h5",
                str(tmp_path / "base.h5"),
                "--base-year",
                str(BASE),
                "--target-year",
                str(TARGET),
                "--vintage",
                "realized",
                "--no-series",
                "--methods",
                "uniform_per_capita",
                "--quantities",
                "soi_wages",
                "--output-dir",
                str(tmp_path / "report"),
            ]
        )
    assert not (tmp_path / "report").exists()


def test_base_reader_adds_age_cells_beside_raw_ages(tmp_path):
    _write_base(tmp_path / "base.h5")
    person = us.read_us_base_frame(tmp_path / "base.h5", BASE).person
    cells = dict(zip(person["age"], person[us.AGE_CELL_COLUMN], strict=True))
    assert cells == {5: 5, 30: 30, 50: 50, 70: 70, 80: 80, 82: 80, 85: 85, 90: 85}


def test_static_aging_places_every_banded_age_in_a_census_cell(cli_report):
    """Ages 82 and 90 sit inside pooled cells. Static aging refuses a weighted
    person outside every cell, so its rows exist only because the cells
    placed them; and the cell filters count the same people as raw ages."""
    root, report, _ = cli_report
    row = _rows(report, "static_aging", "census_population_65_plus_female", COUNT)
    frame = us.read_us_base_frame(root / "base.h5", BASE)
    person = frame.person
    weights = frame.resolve_weights("person").values
    old_women = (person["age"].to_numpy() >= 65) & person["is_female"].to_numpy()
    assert set(person.loc[old_women, "age"]) >= {82, 90}
    assert row["predicted_base"] == pytest.approx(float(weights[old_women].sum()))
    assert report["diagnostics"]["static_aging"]["fraction_within_10pct"] > 0


def test_census_parser_refuses_incomplete_or_inconsistent_rows():
    data = us.read_capture(us.CENSUS_CAPTURE)
    table = pd.read_csv(io.BytesIO(data))
    dropped = table[~((table["SEX"] == 1) & (table["AGE"] == 40))]
    with pytest.raises(BackcastInputError, match="lacks 6 \\(year, sex, age\\) rows"):
        us.census_population(dropped.to_csv(index=False).encode())
    shifted = table.copy()
    shifted.loc[(shifted["SEX"] == 2) & (shifted["AGE"] == 40), "POPESTIMATE2024"] += 5
    with pytest.raises(BackcastInputError, match="do not sum"):
        us.census_population(shifted.to_csv(index=False).encode())
    negative = table.copy()
    negative.loc[0, "POPESTIMATE2024"] = -1
    with pytest.raises(BackcastInputError, match="negative count"):
        us.census_population(negative.to_csv(index=False).encode())
    # A row outside the published keys is refused, not dropped: an age-101
    # male row would otherwise reach the demographic cells.
    old_men = table[(table["SEX"] == 1) & (table["AGE"] == 100)].assign(AGE=101)
    extra = pd.concat([table, old_men])
    with pytest.raises(BackcastInputError, match="6 \\(year, sex, age\\) rows outside"):
        us.census_population(extra.to_csv(index=False).encode())
    fractional = table.astype({"AGE": float})
    fractional.loc[fractional["AGE"] == 40, "AGE"] = 40.5
    with pytest.raises(BackcastInputError, match="non-integer AGE code"):
        us.census_population(fractional.to_csv(index=False).encode())


def test_base_reader_refuses_the_wrong_year_or_extra_weights(tmp_path):
    _write_base(tmp_path / "base.h5", year=2022)
    with pytest.raises(BackcastInputError, match="not base year 2023"):
        us.read_us_base_frame(tmp_path / "base.h5", 2023)
    _write_base(tmp_path / "weighted.h5", extra_weight=True)
    with pytest.raises(BackcastInputError, match="only household weights"):
        us.read_us_base_frame(tmp_path / "weighted.h5", BASE)
    frame = us.read_us_base_frame(tmp_path / "base.h5", 2022)
    assert frame.metadata["time_period"] == 2022


def test_methods_and_variants_are_named_and_checked():
    methods = us.us_methods(
        ["uniform_per_capita", "static_aging"], ["tight:max_weight_ratio=2"]
    )
    assert [m.name for m in methods] == ["uniform_per_capita", "static_aging", "tight"]
    assert "max_weight_ratio=2" in methods[2].description
    # A raking variant sets Adam's own settings to null; test_backcast runs
    # one.
    (raking,) = us.us_methods(
        [],
        [
            'raking:method="raking",epochs=null,learning_rate=null,'
            "l2_lambda=null,seed=null"
        ],
    )
    for setting in ("method=raking", "epochs=None", "seed=None", "anchor=frame"):
        assert setting in raking.description
    with pytest.raises(BackcastInputError, match="Unknown method"):
        us.us_methods(["raking"])
    with pytest.raises(BackcastInputError, match="NAME:key=value"):
        us.us_methods([], ["tight"])
    with pytest.raises(BackcastInputError, match="not key=value"):
        us.us_methods([], ["tight:max_weight_ratio"])
    # A repeat would keep the last value silently, and ``anchor`` decides
    # whether cell counts are marked as fitted.
    with pytest.raises(BackcastInputError, match="'anchor' more than once"):
        us.us_methods([], ['tight:anchor="frame",anchor="projection"'])
    with pytest.raises(BackcastInputError, match="not key=value"):
        us.us_methods([], ["tight: =2"])
    # One string would read as its characters, and a mapping of flags as its
    # keys, its False values ignored.
    with pytest.raises(BackcastInputError, match="names .*not one string"):
        us.us_methods("static_aging")
    with pytest.raises(BackcastInputError, match="variants .*not one string"):
        us.us_methods([], "tight:max_weight_ratio=2")
    with pytest.raises(BackcastInputError, match="names .*not a mapping"):
        us.us_methods({"static_aging": False})
    with pytest.raises(BackcastInputError, match="variants .*is a sequence, not None"):
        us.us_methods([], None)
    with pytest.raises(BackcastInputError, match="not a method name"):
        us.us_methods(["static_aging", ""])
    with pytest.raises(BackcastInputError, match="not a variant spec"):
        us.us_methods([], [3])


def test_an_engine_outturn_names_each_column_once():
    """An outturn's columns are its statistic, a set: a bare string would
    read as its characters, and a repeat or a non-column would measure
    something else."""
    given = {
        "parameter": SS_PATH,
        "series": "synthetic.series",
        "first_year": 2022,
        "last_year": 2023,
        "note": "synthetic",
    }
    for columns, message in (
        ("social_security_retirement", "not one string"),
        # Empty bytes would read as no columns: every column that follows.
        (b"", "not one string"),
        (bytearray(b""), "not one string"),
        (memoryview(b""), "not one string"),
        ({"social_security_retirement": True}, "not a mapping"),
        (5, "is a sequence, not 5"),
        (
            ("social_security_retirement", "social_security_retirement"),
            "more than once",
        ),
        (("social_security_retirement", ""), "not a column name"),
        (("social_security_retirement", 3), "not a column name"),
    ):
        with pytest.raises(ValueError, match=message):
            us.EngineOutturn(**given, columns=columns)
    once = us.EngineOutturn(**given, columns=iter(["social_security_retirement"]))
    assert once.columns == ("social_security_retirement",)


def test_series_files_need_a_source_year_keys_and_series_ids(tmp_path):
    path = tmp_path / "series.json"
    path.write_text(json.dumps({"totals": {"a": {"2023": 1.0}}}))
    with pytest.raises(BackcastInputError, match="names no source"):
        us.read_series(path)
    path.write_text(json.dumps({"source": "x", "totals": {"a": {"twenty": 1.0}}}))
    with pytest.raises(BackcastInputError, match="non-year key"):
        us.read_series(path)
    path.write_text(json.dumps({"source": "x", "extra": {}}))
    with pytest.raises(BackcastInputError, match="unknown keys"):
        us.read_series(path)
    path.write_text(json.dumps({"source": "x", "totals": {"a": {"2023": 1.0}}}))
    with pytest.raises(BackcastInputError, match=r"totals \['a'\] no series_ids"):
        us.read_series(path)
    path.write_text(json.dumps({"source": "x", "population": {"2023": 1.0}}))
    with pytest.raises(BackcastInputError, match="no population_series"):
        us.read_series(path)
    # A JSON integer too large for a float is refused by name and year.
    path.write_text(
        '{"source": "x", "totals": {"a": {"2023": 1' + "0" * 400 + "}}, "
        '"series_ids": {"a": "s"}}'
    )
    with pytest.raises(BackcastInputError, match="2023 is an integer too large"):
        us.read_series(path)


def test_series_files_read_numbers_as_written(tmp_path):
    """The round-15 review's third lead. The reader parsed JSON numbers as
    floats, so totals of 3e-324 and 7e-324 both read as 5e-324 and grew by
    1, not 7/3, before the harness's number check saw them. They are read
    as decimals: one a float rounds below its normal range, or holds only
    past its range, is refused by name and year; a normal value reads as
    the float JSON gave before."""
    path = tmp_path / "series.json"

    def read(levels: str):
        path.write_text(
            '{"source": "x", "totals": {"a": {' + levels + "}}, "
            '"series_ids": {"a": "s"}}'
        )
        return us.read_series(path)

    with pytest.raises(
        BackcastInputError,
        match=r"total 'a' 2023 is 3E-324, which a float holds only as 5e-324, "
        r"more than one part in 2\*\*53 away",
    ):
        read('"2023": 3e-324, "2024": 7e-324')
    with pytest.raises(
        BackcastInputError, match=r"total 'a' 2023 is 1E\+400, past a float's range"
    ):
        read('"2023": 1e400, "2024": 1.0')
    with pytest.raises(BackcastInputError, match="total 'a' 2024 is not finite"):
        read('"2023": 1.0, "2024": NaN')
    levels = dict(
        read('"2023": 0.1, "2024": 1.379268e12, "2025": 7').series.totals["a"]
    )
    assert levels == {2023: 0.1, 2024: 1.379268e12, 2025: 7.0}
    assert {type(level) for level in levels.values()} == {float}


def test_a_base_weight_a_float_does_not_hold_is_refused(tmp_path):
    """The round-15 verify pass: the base loader read household weights as
    floats, so an int64 weight of 2**53 + 1 counted as 2**53, where the
    harness refuses such a value in any column it measures. It is refused
    by name; a weight a float holds is read as before."""
    weights = np.full(120, 1_000_000, dtype="int64")
    weights[0] = 2**53 + 1
    _write_base(tmp_path / "late.h5", weights=weights)
    with pytest.raises(
        BackcastInputError, match=r"Column 'household_weight' holds 9007199254740993"
    ):
        us.read_us_base_frame(tmp_path / "late.h5", BASE)
    weights[0] = 2**53
    _write_base(tmp_path / "held.h5", weights=weights)
    frame = us.read_us_base_frame(tmp_path / "held.h5", BASE)
    assert frame.weights_for("household").values[0] == 2.0**53


def test_series_files_name_their_projected_inputs_by_slot(tmp_path):
    path = tmp_path / "series.json"
    named = {
        "source": "x",
        "totals": {"a": {"2023": 1.0, "2024": 1.1}},
        "series_ids": {"a": "some.series"},
    }
    path.write_text(json.dumps({**named, "forecast_series": ["some.series"]}))
    with pytest.raises(BackcastInputError, match="has forecast_series"):
        us.read_series(path)
    path.write_text(json.dumps({**named, "projected_inputs": ["some.series"]}))
    with pytest.raises(BackcastInputError, match=r"names \['some.series'\]"):
        us.read_series(path)
    # The population is a slot only when the file gives one.
    path.write_text(json.dumps({**named, "projected_inputs": [POPULATION_INPUT]}))
    with pytest.raises(BackcastInputError, match="not among its inputs"):
        us.read_series(path)
    path.write_text(
        json.dumps(
            {
                **named,
                "population": {"2023": 3.0, "2024": 3.3},
                "population_series": "some.population",
                "projected_inputs": ["a", POPULATION_INPUT],
            }
        )
    )
    assert us.read_series(path).projected_inputs == {"a", POPULATION_INPUT}
    path.write_text(json.dumps(named))
    assert us.read_series(path).projected_inputs == frozenset()
    # An index is a slot too: it moves projected amounts.
    indexed = {**named, "indices": {"cpi": {"2023": 1.0, "2024": 1.03}}}
    path.write_text(json.dumps({**indexed, "projected_inputs": ["cpi"]}))
    assert us.read_series(path).projected_inputs == {"cpi"}


def test_series_files_are_read_strictly(tmp_path):
    """A malformed identity could turn a fitted row into held-out evidence,
    so a series file is refused when a key repeats at any level, when an
    identifier is not a non-empty string with no surrounding spaces (JSON
    null included), when a year is not four ASCII digits, when series_ids
    names no total, or when total_columns is not a list of columns per
    total."""
    path = tmp_path / "series.json"
    named = {
        "source": "x",
        "totals": {"a": {"2023": 1.0, "2024": 1.1}},
        "series_ids": {"a": "some.series"},
        "column_series": {"wages": "a", "tips": "a"},
    }
    path.write_text(json.dumps(named))
    assert us.read_series(path).total_columns == {}
    path.write_text(
        '{"source": "x", "totals": {"a": {"2023": 1.0, "2024": 1.1, "2024": 9.9}}, '
        '"series_ids": {"a": "some.series"}}'
    )
    with pytest.raises(BackcastInputError, match="repeats the key '2024'"):
        us.read_series(path)
    path.write_text(
        '{"source": "x", "totals": {"a": {"2023": 1.0}}, "series_ids": '
        '{"a": "some.series"}, "series_ids": {"a": "other.series"}}'
    )
    with pytest.raises(BackcastInputError, match="repeats the key 'series_ids'"):
        us.read_series(path)
    # A padded identifier would be another series, silently.
    for bad in (None, 3, "", "  ", " some.series"):
        path.write_text(json.dumps({**named, "series_ids": {"a": bad}}))
        with pytest.raises(BackcastInputError, match="non-empty string"):
            us.read_series(path)
    # Python reads fullwidth digits as an integer, so "２０２４" would be a
    # second 2024 that silently wins; a year is four ASCII digits.
    path.write_text(
        json.dumps(
            {**named, "totals": {"a": {"2024": 1.0, "\uff12\uff10\uff12\uff14": 9.0}}}
        )
    )
    with pytest.raises(BackcastInputError, match="non-year key"):
        us.read_series(path)
    path.write_text(json.dumps({**named, "series_ids": {"a": "s", "ghost": "t"}}))
    with pytest.raises(BackcastInputError, match=r"names \['ghost'\]"):
        us.read_series(path)
    path.write_text(json.dumps({**named, "column_series": {"wages": None}}))
    with pytest.raises(BackcastInputError, match="non-empty string"):
        us.read_series(path)
    path.write_text(json.dumps({**named, "totals": {"a": {"2023": "1.0"}}}))
    with pytest.raises(BackcastInputError, match="not a number"):
        us.read_series(path)
    path.write_text(
        json.dumps(
            {
                **named,
                "population": {"2023": 3.0, "2024": 3.3},
                "population_series": None,
            }
        )
    )
    with pytest.raises(BackcastInputError, match="no population_series"):
        us.read_series(path)
    path.write_text(json.dumps({**named, "population_series": "p"}))
    with pytest.raises(BackcastInputError, match="population_series and no"):
        us.read_series(path)
    for bad in ({"a": "wages"}, {"a": [None]}, ["a"]):
        path.write_text(json.dumps({**named, "total_columns": bad}))
        with pytest.raises(BackcastInputError, match="lists of column names"):
            us.read_series(path)
    path.write_text(json.dumps({**named, "total_columns": {"a": ["wages"]}}))
    assert us.read_series(path).total_columns == {"a": ("wages",)}


SS_PATH = "calibration.gov.irs.soi.social_security"
#: A policyengine-us version that ENGINE_OUTTURNS lists: the one these tests'
#: engine values were read from. uv.lock now pins 2.239.23, whose population
#: file is the same as 2.145.3's. Its SOI files hold two more tax years, 2022
#: and 2023, so its ENGINE_OUTTURNS entries differ.
ENGINE_VERSION = "2.145.3"
POPULATION_PATH = "calibration.gov.census.populations.total"
#: The policyengine-us 2.145.3 population parameter
#: (calibration/gov/census/populations/total.yaml, CBO's Demographic Outlook).
ENGINE_POPULATION = {
    2022: 339_654_000.0,
    2023: 342_835_000.0,
    2024: 346_588_000.0,
    2025: 349_806_000.0,
}
#: policyengine-us 2.145.3's SOI Social Security total after tax year 2021: the
#: TY2021 SOI value grown by calibration/gov/cbo/social_security.yaml, which
#: holds SSA Table 4.A3 calendar-year payments (millions) through 2023.
ENGINE_SOI_SOCIAL_SECURITY = {
    year: 791_161_174_000 * payments / 1_133_191
    for year, payments in {2022: 1_231_707, 2023: 1_379_268}.items()
}


def _fake_engine(monkeypatch, calls=None, social_security=None):
    def engine_parameters(columns, years):
        if calls is not None:
            calls.append(tuple(years))
        values = social_security or {
            year: 1.0e12 * 1.05 ** (year - 2023) for year in years
        }
        return (
            {SS_PATH: {year: values[year] for year in years}},
            {},
            {column: SS_PATH for column in us.SOCIAL_SECURITY_COLUMNS},
            (POPULATION_PATH, {year: ENGINE_POPULATION[year] for year in years}),
        )

    monkeypatch.setattr(us, "_engine_parameters", engine_parameters)
    monkeypatch.setattr(us, "_engine_version", lambda: ENGINE_VERSION)


def test_engine_series_are_refused_across_the_social_security_break(
    monkeypatch, tmp_path
):
    calls = []
    _fake_engine(monkeypatch, calls)
    _write_base(tmp_path / "base.h5")
    frame = us.read_us_base_frame(tmp_path / "base.h5", BASE)
    with pytest.raises(BackcastInputError, match="change basis between 2023 and 2024"):
        us._engine_series(frame, (2023, 2024))
    chosen = us._engine_series(frame, (2024, 2025))
    assert chosen.column_series["social_security_retirement"] == SS_PATH
    assert chosen.series_ids == {SS_PATH: us.ENGINE_SERIES_PREFIX + SS_PATH}
    assert chosen.population == {2024: 346_588_000.0, 2025: 349_806_000.0}
    assert chosen.population_series == us.ENGINE_SERIES_PREFIX + POPULATION_PATH
    assert calls == [(2023, 2024), (2024, 2025)]


def test_engine_comparator_grows_weights_by_the_engine_population(
    monkeypatch, tmp_path
):
    """The engine grows every weight by its own population parameter, not by
    the Census estimates; the comparator must too. The two differ: 2024 to
    2025 is 349,806,000 / 346,588,000 in the engine and 341,784,857 /
    340,003,797 in Census Vintage 2025."""
    _fake_engine(monkeypatch)
    _write_base(tmp_path / "base.h5", year=2024)
    arguments = [
        "--base-h5",
        str(tmp_path / "base.h5"),
        "--base-year",
        "2024",
        "--target-year",
        "2025",
        "--series-from-engine",
        "--methods",
        "uniform_per_capita,uniform_aggregate",
        "--quantities",
        "census_population_total,ssa_oasdi_benefit_payments",
    ]
    with pytest.raises(BackcastInputError, match="pass --vintage mixed"):
        us.main([*arguments, "--vintage", "realized", "--output-dir", "unused"])
    us.main([*arguments, "--vintage", "mixed", "--output-dir", str(tmp_path / "out")])
    report = json.loads((tmp_path / "out" / "backcast.json").read_text())
    engine_growth = 349_806_000 / 346_588_000
    census_growth = 341_784_857 / 340_003_797
    assert abs(engine_growth - census_growth) > 0.003
    for method in ("uniform_per_capita", "uniform_aggregate"):
        diagnostics = report["diagnostics"][method]
        assert diagnostics["population_growth"] == pytest.approx(engine_growth)
    assert report["input_series"]["population"] == (
        us.ENGINE_SERIES_PREFIX + POPULATION_PATH
    )
    # The engine fits its own population, not Census's estimate of it.
    total = _rows(report, "uniform_per_capita", "census_population_total", COUNT)
    assert total["role"] == HELD_OUT
    assert total["predicted_growth"] == pytest.approx(engine_growth)
    assert total["actual_growth"] == pytest.approx(census_growth)
    # Its Social Security series is the engine's, not SSA's payments.
    payments = _rows(report, "uniform_per_capita", "ssa_oasdi_benefit_payments", AMOUNT)
    assert payments["role"] == HELD_OUT
    assert payments["predicted_growth"] == pytest.approx(1.05)
    assert report["vintage"] == "mixed"


def test_census_demographics_are_never_a_forecast(tmp_path):
    _write_base(tmp_path / "base.h5")
    with pytest.raises(BackcastInputError, match="Census demographics are outturns"):
        us.main(
            [
                "--base-h5",
                str(tmp_path / "base.h5"),
                "--base-year",
                str(BASE),
                "--target-year",
                str(TARGET),
                "--vintage",
                "forecast",
                "--no-series",
                "--output-dir",
                str(tmp_path / "report"),
            ]
        )


def _bound_names(tree: ast.AST) -> set[str]:
    """Every name a function body binds: assignment, tuple unpacking, a for
    or with target, a walrus and a deletion (a name in Store or Del context),
    an except alias, an import, a nested def or class, and a match capture."""
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
            bound.add(node.id)
        elif isinstance(node, ast.ExceptHandler | ast.MatchAs | ast.MatchStar):
            if node.name:
                bound.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bound.add(node.rest)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            bound |= {
                (alias.asname or alias.name).split(".")[0] for alias in node.names
            }
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            bound.add(node.name)
    return bound


def test_the_settings_guard_sees_every_binding():
    sample = textwrap.dedent(
        """
        def f(read):
            a = 1
            b, (c, *d) = read
            for e in read:
                pass
            with read as g:
                pass
            if (h := read):
                pass
            del read
            try:
                pass
            except ValueError as i:
                pass
            import j
            import k.sub
            from m import n as o
            def p():
                pass
            class q:
                pass
            match read:
                case [r, *s]:
                    pass
                case {"x": 1, **t}:
                    pass
                case u:
                    pass
        """
    )
    names = set("abcdeghijkopqrstu") | {"f", "read"}
    assert _bound_names(ast.parse(sample)) == names


def test_static_aging_settings_are_the_annual_builders():
    """Every setting the annual builder gives ``static_aging`` under its
    default aging method (``adam``) is in STATIC_AGING_SETTINGS with the
    builder's value: a literal there, a constant of the builder's module, or
    the default of the builder parameter it passes. ``max_weight_ratio``
    defaults to None, which the Adam branch resolves to the builder's cap
    in the statement just before its options; nothing outside the raking
    branch binds it otherwise. The options are changed afterwards only
    under raking (its ladder's pooling) and used only in the one
    ``static_aging`` call. The builder's command line passes those
    parameters and the aging method explicitly, so its defaults must agree
    too. That call passes the harness's inputs, those options and, with a
    marital margin only, ``nested``."""
    from microcosm.build import us_annual_static_aging as builder_module

    builder = builder_module.build_annual_static_aging
    defaults = inspect.signature(builder).parameters
    parser = builder_module.command_parser()
    assert defaults["aging_method"].default == "adam"
    assert parser.get_default("aging_method") == "adam"
    tree = ast.parse(inspect.getsource(builder))
    assigned = _bound_names(tree)

    def raking(test):
        """Whether an ``if`` test holds only when the method is raking."""
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
            test = test.values[0]
        return ast.unparse(test) == "aging_method == RAKING"

    options = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and [ast.unparse(target) for target in node.targets] == ["aging_options"]
        and isinstance(node.value, ast.Dict)
        and any(
            isinstance(key, ast.Constant)
            and key.value == "method"
            and ast.unparse(value) == "ADAM"
            for key, value in zip(node.value.keys, node.value.values, strict=True)
        )
    ]
    assert len(options) == 1
    (adam,) = options
    # The branch on the method: raking in its body, Adam in its else.
    (branch,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "aging_method == RAKING"
        and any(statement is adam for statement in node.orelse)
    ]
    position = next(
        index for index, statement in enumerate(branch.orelse) if statement is adam
    )
    assert position > 0
    resolution = branch.orelse[position - 1]
    assert ast.unparse(resolution) == (
        "if max_weight_ratio is None:\n    max_weight_ratio = _DEFAULT_MAX_WEIGHT_RATIO"
    )
    in_raking = {
        id(node)
        for guard in ast.walk(tree)
        if isinstance(guard, ast.If) and raking(guard.test)
        for statement in guard.body
        for node in ast.walk(statement)
    }
    resolved = {id(node) for node in ast.walk(resolution)}
    rebinds = [
        ast.unparse(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
        and node.id == "max_weight_ratio"
        and isinstance(node.ctx, ast.Store | ast.Del)
        and id(node) not in in_raking | resolved
    ]
    assert not rebinds, "the builder binds max_weight_ratio outside raking"
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "static_aging"
    ]
    assert len(calls) == 1
    (call,) = calls
    named = {keyword.arg for keyword in call.keywords if keyword.arg is not None}
    assert named == {"base_year", "years", "demographics", "series", "column_series"}
    spread = [keyword.value for keyword in call.keywords if keyword.arg is None]
    assert [ast.unparse(value) for value in spread] == [
        "aging_options",
        "{'nested': nested} if nested else {}",
    ]
    # Every other use of the options is a binding or sits under raking.
    stray = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
        and node.id == "aging_options"
        and node is not spread[0]
        and id(node) not in in_raking
        and not any(node is target for target in adam.targets)
    ]
    assert not stray, f"the builder uses aging_options outside raking: {stray}"
    settings = {}
    for key, value in zip(adam.value.keys, adam.value.values, strict=True):
        assert isinstance(key, ast.Constant), ast.unparse(adam.value)
        if isinstance(value, ast.Constant):
            settings[key.value] = value.value
            continue
        assert isinstance(value, ast.Name), ast.unparse(value)
        if value.id in defaults:
            default = defaults[value.id].default
            assert parser.get_default(value.id) == default, value.id
            if value.id == "max_weight_ratio":
                assert default is None
                # Resolved just before the options, as checked above.
                default = builder_module._DEFAULT_MAX_WEIGHT_RATIO
            else:
                assert value.id not in assigned, f"the builder reassigns {value.id}"
            settings[key.value] = default
        else:
            assert value.id not in assigned, f"the builder binds {value.id}"
            settings[key.value] = getattr(builder_module, value.id)
    assert settings == dict(us.STATIC_AGING_SETTINGS)
    assert us.STATIC_AGING_SETTINGS["max_weight_ratio"] == 5.0
    with pytest.raises(TypeError):
        us.STATIC_AGING_SETTINGS["epochs"] = 1  # type: ignore[index]


def test_engine_totals_holding_ssa_payments_are_named_by_them(monkeypatch, tmp_path):
    """ENGINE_OUTTURNS says the listed engine's SOI Social Security total grows
    as SSA Table 4.A3 calendar-year payments from 2021 to 2023: a method grown
    by it is fitted to those payments. From 2024 it holds CBO's projection and
    keeps the engine's name."""
    _fake_engine(monkeypatch, social_security=ENGINE_SOI_SOCIAL_SECURITY)
    _write_base(tmp_path / "base.h5", year=2022)
    frame = us.read_us_base_frame(tmp_path / "base.h5", 2022)
    years = (2022, 2023)
    chosen = us._engine_series(frame, years)
    engine_id = us.ENGINE_SERIES_PREFIX + SS_PATH
    population_id = us.ENGINE_SERIES_PREFIX + POPULATION_PATH
    assert chosen.series_ids == {SS_PATH: engine_id}
    assert chosen.population_series == population_id
    assert chosen.projected_inputs == {SS_PATH, POPULATION_INPUT}
    named = us.engine_outturn_identities(chosen, us.us_actuals(years), years)
    assert named.series_ids == {SS_PATH: us.SSA_PAYMENTS_SERIES}
    assert named.projected_inputs == {POPULATION_INPUT}
    assert f"{SS_PATH} holds {us.SSA_PAYMENTS_SERIES} over 2022-2023" in named.source

    _fake_engine(monkeypatch)
    later = us._engine_series(frame, (2024, 2025))
    unchanged = us.engine_outturn_identities(
        later, us.us_actuals((2024, 2025)), (2024, 2025)
    )
    assert unchanged == later


def _payments_pair(monkeypatch, tmp_path, social_security=ENGINE_SOI_SOCIAL_SECURITY):
    _fake_engine(monkeypatch, social_security=social_security)
    _write_base(tmp_path / "base.h5", year=2022)
    frame = us.read_us_base_frame(tmp_path / "base.h5", 2022)
    return us._engine_series(frame, (2022, 2023))


def test_engine_identities_come_from_the_versioned_registry(monkeypatch, tmp_path):
    years = (2022, 2023)
    chosen = _payments_pair(monkeypatch, tmp_path)
    actuals = us.us_actuals(years)
    with pytest.raises(BackcastInputError, match="not in ENGINE_OUTTURNS"):
        us.engine_outturn_identities(chosen, actuals, years, engine_version="9.9.9")
    # A parameter the registry maps to two series over one pair is refused.
    twin = us.EngineOutturn(
        parameter=SS_PATH,
        series="another.series",
        first_year=2022,
        last_year=2023,
        note="synthetic",
    )
    monkeypatch.setattr(
        us,
        "ENGINE_OUTTURNS",
        {ENGINE_VERSION: (*us.ENGINE_OUTTURNS[ENGINE_VERSION], twin)},
    )
    with pytest.raises(BackcastInputError, match="more than one outturn series"):
        us.engine_outturn_identities(chosen, actuals, years)
    # Two entries of one series over the pair that sum different columns
    # would leave the statistic to the registry's order.
    registry = tuple(
        outturn for outturn in us.ENGINE_OUTTURNS[ENGINE_VERSION] if outturn is not twin
    )
    (entry, *_) = [
        outturn
        for outturn in registry
        if outturn.parameter == SS_PATH and outturn.holds(*years)
    ]
    other = replace(entry, columns=(*entry.columns, "synthetic_column"))
    monkeypatch.setattr(us, "ENGINE_OUTTURNS", {ENGINE_VERSION: (*registry, other)})
    with pytest.raises(BackcastInputError, match="two statistics of one series"):
        us.engine_outturn_identities(chosen, actuals, years)
    # A statistic is a set: the same columns in another order are one.
    assert len(entry.columns) > 1
    permuted = replace(entry, columns=tuple(reversed(entry.columns)))
    monkeypatch.setattr(us, "ENGINE_OUTTURNS", {ENGINE_VERSION: (*registry, permuted)})
    named = us.engine_outturn_identities(chosen, actuals, years)
    assert named.series_ids == {SS_PATH: us.SSA_PAYMENTS_SERIES}
    # An entry with no columns means every column that follows the parameter,
    # and the refusal says so rather than printing an empty list.
    every = replace(entry, columns=())
    monkeypatch.setattr(us, "ENGINE_OUTTURNS", {ENGINE_VERSION: (*registry, every)})
    with pytest.raises(BackcastInputError, match="every column that follows"):
        us.engine_outturn_identities(chosen, actuals, years)


def test_soi_wages_name_the_one_column_they_measure():
    """In 2.145.3, 24 variables follow SOI's wage total, which measures
    ``employment_income_before_lsr`` alone. The registry entry declares that
    column, so the renamed total's statistic is that column. A frame without
    it measures no SOI wages: the total keeps its engine identifier, so no
    row is scored against it, but its values over the pair are still the
    outturn, so it is not a projected input. The actuals corroborate the
    declared statistic only: a revised SOI wage outturn is refused."""
    wages = "calibration.gov.irs.soi.employment_income"
    (entry,) = [
        outturn
        for outturn in us.ENGINE_OUTTURNS[ENGINE_VERSION]
        if outturn.parameter == wages
    ]
    assert entry.series == us.SOI_WAGES_SERIES
    assert entry.columns == ("employment_income_before_lsr",)
    assert us.us_quantity("soi_wages").amount_columns == entry.columns
    years = (2020, 2021)
    totals = {wages: {2020: 9.0e12, 2021: 9.9e12}}

    def engine(columns):
        return us.SeriesInputs(
            series=SeriesProjection(totals=totals),
            column_series=dict.fromkeys(columns, wages),
            series_ids={wages: us.ENGINE_SERIES_PREFIX + wages},
            source="synthetic engine",
            projected_inputs=frozenset({wages}),
        )

    both = engine(("employment_income_before_lsr", "tip_income"))
    named = us.engine_outturn_identities(
        both, ActualSet([]), years, [], engine_version=ENGINE_VERSION
    )
    assert named.series_ids == {wages: us.SOI_WAGES_SERIES}
    assert dict(named.total_columns) == {wages: ("employment_income_before_lsr",)}
    assert named.projected_inputs == frozenset()
    tips_only = engine(("tip_income",))
    kept = us.engine_outturn_identities(
        tips_only, ActualSet([]), years, [], engine_version=ENGINE_VERSION
    )
    assert kept.series_ids == tips_only.series_ids
    assert dict(kept.total_columns) == {}
    assert kept.column_series == tips_only.column_series
    assert kept.projected_inputs == frozenset()
    assert (
        f"{wages} holds {us.SOI_WAGES_SERIES} over 2020-2021" in kept.source
        and "['employment_income_before_lsr'], which its statistic sums, do not "
        "follow it on this frame"
        in kept.source
    )
    # The same holds when the declared column is on the frame but follows
    # another total.
    split = replace(
        engine(("employment_income_before_lsr", "tip_income")),
        column_series={
            "employment_income_before_lsr": "other",
            "tip_income": wages,
        },
    )
    assert (
        us.engine_outturn_identities(
            split, ActualSet([]), years, [], engine_version=ENGINE_VERSION
        ).projected_inputs
        == frozenset()
    )
    soi = us.us_quantity("soi_wages")
    source = us.Source(
        url="https://example.gov/soi.html",
        retrieved="2026-12-08",
        sha256="0" * 64,
        locator="synthetic",
        publisher="synthetic",
    )

    def outturns(growth):
        return ActualSet(
            us.Actual(
                soi.name,
                year,
                "tax_year",
                {AMOUNT: value},
                source,
                series=us.SOI_WAGES_SERIES,
                kind=OUTTURN,
            )
            for year, value in ((2020, 9.0e12), (2021, 9.0e12 * growth))
        )

    assert us.engine_outturn_identities(
        both, outturns(1.1), years, [soi], engine_version=ENGINE_VERSION
    ).series_ids == {wages: us.SOI_WAGES_SERIES}
    with pytest.raises(BackcastInputError, match="another vintage of the series"):
        us.engine_outturn_identities(
            both, outturns(1.12), years, [soi], engine_version=ENGINE_VERSION
        )


def test_engine_indices_count_as_projections(monkeypatch, tmp_path):
    """An engine index after its last outturn is a CBO projection like the
    engine's totals, so it is named a projected input."""

    def engine_parameters(columns, years):
        return (
            {SS_PATH: {year: 1.0e12 for year in years}},
            {"calibration.gov.example.cpi": {year: 1.0 for year in years}},
            {column: SS_PATH for column in us.SOCIAL_SECURITY_COLUMNS},
            (POPULATION_PATH, {year: ENGINE_POPULATION[year] for year in years}),
        )

    monkeypatch.setattr(us, "_engine_parameters", engine_parameters)
    monkeypatch.setattr(us, "_engine_version", lambda: ENGINE_VERSION)
    _write_base(tmp_path / "base.h5")
    frame = us.read_us_base_frame(tmp_path / "base.h5", BASE)
    chosen = us._engine_series(frame, (2024, 2025))
    assert chosen.projected_inputs == {
        SS_PATH,
        "calibration.gov.example.cpi",
        POPULATION_INPUT,
    }


def test_a_forecast_matching_an_actual_stays_a_projection():
    """Matching growth never names a total: an engine total the registry does
    not list keeps its engine identity, even when it grows exactly as CBO's
    published projection (here at twice its level)."""
    years = (2025, 2029)
    actuals = us.us_actuals(years)
    retired = [actuals.get("cbo_retirement", year).values[AMOUNT] for year in years]
    path = "calibration.gov.example.retirement_projection"
    chosen = us.SeriesInputs(
        series=SeriesProjection(
            totals={
                path: {
                    year: 2 * value for year, value in zip(years, retired, strict=True)
                }
            }
        ),
        column_series={"social_security_retirement": path},
        series_ids={path: us.ENGINE_SERIES_PREFIX + path},
        source="synthetic forecast",
        projected_inputs=frozenset({path}),
    )
    growth = retired[1] / retired[0]
    assert chosen.series.totals[path][2029] / chosen.series.totals[path][2025] == (
        pytest.approx(growth, rel=1e-12)
    )
    same = us.engine_outturn_identities(
        chosen, actuals, years, engine_version=ENGINE_VERSION
    )
    assert same == chosen


def test_engine_outturns_must_agree_with_the_captured_outturn(monkeypatch, tmp_path):
    """The registry names the series; the actuals only corroborate it. A
    revised outturn that grows otherwise is refused. A frame where one of
    the columns the entry declares follows another series measures no
    statistic of the total, which keeps the engine's name."""
    years = (2022, 2023)
    chosen = _payments_pair(monkeypatch, tmp_path)
    actuals = us.us_actuals(years)
    payments = us.us_quantity("ssa_oasdi_benefit_payments")
    later = actuals.get(payments.name, 2023)
    revised = ActualSet(
        [
            actuals.get(payments.name, 2022),
            replace(later, values={AMOUNT: later.values[AMOUNT] * 1.01}),
        ]
    )
    with pytest.raises(BackcastInputError, match="another vintage of the series"):
        us.engine_outturn_identities(chosen, revised, years, [payments])
    # A fifth column that follows the total (the engine also uprates
    # social_security by it) leaves the declared statistic at the four types:
    # the total is renamed and the revision refused, as before.
    wider = replace(
        chosen, column_series={**chosen.column_series, "social_security": SS_PATH}
    )
    with pytest.raises(BackcastInputError, match="another vintage of the series"):
        us.engine_outturn_identities(wider, revised, years, [payments])
    named = us.engine_outturn_identities(wider, actuals, years, [payments])
    assert named.series_ids[SS_PATH] == us.SSA_PAYMENTS_SERIES
    assert named.total_columns == {SS_PATH: us.SOCIAL_SECURITY_COLUMNS}
    # Only a quantity that sums exactly the declared statistic corroborates
    # it: one type's payments from the same series, though every column of
    # it follows the total, is another statistic and tests nothing.
    retirement = Quantity(
        "retirement_payments",
        "synthetic",
        "person",
        (AMOUNT,),
        ("social_security_retirement",),
    )
    part = ActualSet(replace(actual, quantity=retirement.name) for actual in revised)
    assert (
        us.engine_outturn_identities(chosen, part, years, [retirement]).series_ids[
            SS_PATH
        ]
        == us.SSA_PAYMENTS_SERIES
    )
    # A filtered sum of the same four columns is another statistic too: the
    # harness holds it out, so it does not refuse the run here either.
    older = Quantity(
        "older_payments",
        "synthetic",
        "person",
        (AMOUNT,),
        us.SOCIAL_SECURITY_COLUMNS,
        filters=(Filter("age", low=65),),
    )
    filtered = ActualSet(replace(actual, quantity=older.name) for actual in revised)
    assert (
        us.engine_outturn_identities(chosen, filtered, years, [older]).series_ids[
            SS_PATH
        ]
        == us.SSA_PAYMENTS_SERIES
    )
    # One column follows a total the registry does not list. The SOI Social
    # Security entry declares all four types as its statistic, so the total
    # now drives three of them and measures nothing a quantity scores: it
    # keeps its engine name, and the revision passes unexamined. Its values
    # over the pair are still the outturn, so it is not a projected input.
    other = "calibration.gov.example.survivors"
    partial = replace(
        chosen,
        series=SeriesProjection(
            totals={
                **chosen.series.totals,
                other: {2022: 1.0e11, 2023: 1.2e11},
            }
        ),
        column_series={
            **chosen.column_series,
            "social_security_survivors": other,
        },
        series_ids={**chosen.series_ids, other: us.ENGINE_SERIES_PREFIX + other},
        projected_inputs=chosen.projected_inputs | {other},
    )
    kept = us.engine_outturn_identities(partial, revised, years, [payments])
    assert kept.series_ids == partial.series_ids
    assert kept.total_columns == partial.total_columns
    assert kept.projected_inputs == partial.projected_inputs - {SS_PATH}
    assert "['social_security_survivors'], which its statistic sums" in kept.source


def test_engine_comparator_fits_ssa_payments_where_the_engine_holds_them(
    monkeypatch, tmp_path
):
    _fake_engine(monkeypatch, social_security=ENGINE_SOI_SOCIAL_SECURITY)
    _write_base(tmp_path / "base.h5", year=2022)
    us.main(
        [
            "--base-h5",
            str(tmp_path / "base.h5"),
            "--base-year",
            "2022",
            "--target-year",
            "2023",
            "--series-from-engine",
            "--vintage",
            MIXED,
            "--methods",
            "uniform_per_capita,uniform_aggregate",
            "--quantities",
            "ssa_oasdi_benefit_payments",
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    report = json.loads((tmp_path / "out" / "backcast.json").read_text())
    assert report["input_series"]["totals"] == {SS_PATH: us.SSA_PAYMENTS_SERIES}
    assert report["input_series"]["projected"] == [POPULATION_INPUT]
    payments = _rows(report, "uniform_per_capita", "ssa_oasdi_benefit_payments", AMOUNT)
    assert payments["role"] == TARGETED
    assert payments["predicted_growth"] == pytest.approx(1_379_268 / 1_231_707)
    assert payments["actual_growth"] == pytest.approx(1_379_268 / 1_231_707)
    aggregate = _rows(report, "uniform_aggregate", "ssa_oasdi_benefit_payments", AMOUNT)
    assert aggregate["role"] == HELD_OUT


def _write_trustees(path: Path, *, years=(2024, 2025), top=90, drop=None) -> None:
    rows = [
        {"Year": year, "Age": age, "M Tot": 1_000.0 + age, "F Tot": 1_100.0 + age}
        for year in years
        for age in range(top + 1)
        if (year, age) != drop
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


def _register_trustees(
    monkeypatch, path: Path, *, report_year=2024, years=(2024, 2025), top=90
) -> None:
    """List ``path``'s digest in TRUSTEES_POPULATION_FILES, as a checked file."""
    entry = us.TrusteesPopulationFile(
        name=f"SSPopJul_TR{report_year}.csv",
        report_year=report_year,
        years=years,
        top_age=top,
        url="synthetic",
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(
        us,
        "TRUSTEES_POPULATION_FILES",
        {**us.TRUSTEES_POPULATION_FILES, digest: entry},
    )


def test_trustees_population_files_are_listed_and_checked_before_use(
    monkeypatch, tmp_path
):
    path = tmp_path / "SSPopJul_TR2024.csv"
    _write_trustees(path)
    with pytest.raises(BackcastInputError, match="not in TRUSTEES_POPULATION_FILES"):
        us.check_trustees_population(path)
    _register_trustees(monkeypatch, path)
    assert us.check_trustees_population(path).report_year == 2024
    cases = [
        (dict(drop=(2025, 40)), {}, r"lacks ages \[40\] in 2025"),
        # Every year truncated alike still lacks the listed top ages.
        (dict(top=89), dict(top=100), r"lacks ages \[90, 91, 92, 93, 94\] in 2024"),
        (dict(top=91), {}, r"has ages \[91\] outside 0 to 90 in 2024"),
        (dict(years=(2024,)), {}, "has 1 years from 2024 to 2024"),
    ]
    for written, listed, message in cases:
        _write_trustees(path, **written)
        _register_trustees(monkeypatch, path, **listed)
        with pytest.raises(BackcastInputError, match=message):
            us.check_trustees_population(path)
    _write_trustees(path)
    table = pd.read_csv(path)
    for changed, message in (
        (pd.concat([table, table.head(1)]), "repeats rows"),
        (table.assign(**{"M Tot": -1.0}), "negative totals"),
        (table.drop(columns="F Tot"), "lacks"),
    ):
        changed.to_csv(path, index=False)
        _register_trustees(monkeypatch, path)
        with pytest.raises(BackcastInputError, match=message):
            us.check_trustees_population(path)


def test_listed_trustees_files_name_their_report():
    for digest, entry in us.TRUSTEES_POPULATION_FILES.items():
        assert len(digest) == 64 and int(digest, 16) >= 0
        assert entry.name == f"SSPopJul_TR{entry.report_year}.csv"
        assert entry.url.endswith(f"/{entry.report_year}/{entry.name}")
        first, last = entry.years
        assert first < entry.report_year < last
        assert entry.top_age >= us.AGE_TOP


def test_trustees_demographics_are_a_projection(monkeypatch, tmp_path):
    _write_base(tmp_path / "base.h5", year=2024)
    _write_trustees(tmp_path / "population.csv")
    _register_trustees(monkeypatch, tmp_path / "population.csv")
    arguments = [
        "--base-h5",
        str(tmp_path / "base.h5"),
        "--base-year",
        "2024",
        "--target-year",
        "2025",
        "--demographics",
        str(tmp_path / "population.csv"),
        "--no-series",
        "--methods",
        "uniform_per_capita,static_aging",
        "--quantities",
        "census_population_total,census_population_65_plus_female",
    ]
    with pytest.raises(BackcastInputError, match="Trustees population is a projection"):
        us.main([*arguments, "--vintage", "realized", "--output-dir", "unused"])
    us.main([*arguments, "--vintage", MIXED, "--output-dir", str(tmp_path / "out")])
    report = json.loads((tmp_path / "out" / "backcast.json").read_text())
    # The series is the listed file's, whatever the local file is called.
    trustees = us.SSA_TRUSTEES_SERIES_PREFIX + "SSPopJul_TR2024.csv"
    assert report["input_series"]["demographics"] == trustees
    assert report["input_series"]["population"] == trustees
    assert report["input_series"]["projected"] == sorted(
        [DEMOGRAPHICS_INPUT, POPULATION_INPUT]
    )
    # A projected population never fits Census's outturn, under any method.
    for method in ("uniform_per_capita", "static_aging"):
        for quantity in ("census_population_total", "census_population_65_plus_female"):
            assert _rows(report, method, quantity, COUNT)["role"] == HELD_OUT


def test_census_parser_refuses_a_missing_estimate_year():
    data = us.read_capture(us.CENSUS_CAPTURE)
    table = pd.read_csv(io.BytesIO(data)).drop(columns="POPESTIMATE2025")
    with pytest.raises(BackcastInputError, match="estimate years"):
        us.census_population(table.to_csv(index=False).encode())


def test_a_trustees_forecast_must_be_published_by_the_base_year(monkeypatch, tmp_path):
    """The report year comes from the file's listed digest, never its name."""
    _write_base(tmp_path / "base.h5", year=2024)
    _write_trustees(tmp_path / "SSPopJul_TR2025.csv")
    _register_trustees(monkeypatch, tmp_path / "SSPopJul_TR2025.csv", report_year=2025)
    # The same bytes under an earlier report's name are still the 2025 report.
    shutil.copy(tmp_path / "SSPopJul_TR2025.csv", tmp_path / "SSPopJul_TR2023.csv")
    # A file no entry lists is refused, whatever its name says.
    _write_trustees(tmp_path / "SSPopJul_TR2024.csv", years=(2023, 2024, 2025))
    for name, message in (
        ("SSPopJul_TR2025.csv", "published after base year 2024"),
        ("SSPopJul_TR2023.csv", r"2025 Trustees Report \(SSPopJul_TR2025.csv\)"),
        ("SSPopJul_TR2024.csv", "not in TRUSTEES_POPULATION_FILES"),
    ):
        with pytest.raises(BackcastInputError, match=message):
            us.main(
                [
                    "--base-h5",
                    str(tmp_path / "base.h5"),
                    "--base-year",
                    "2024",
                    "--target-year",
                    "2025",
                    "--demographics",
                    str(tmp_path / name),
                    "--vintage",
                    "forecast",
                    "--no-series",
                    "--output-dir",
                    str(tmp_path / "unused"),
                ]
            )


def test_a_forecast_series_file_names_every_total_projected(monkeypatch, tmp_path):
    """Under --vintage forecast every input is a projection made from the
    base year. A series file that leaves a total out of projected_inputs
    calls it an outturn, so the run is refused instead of relabelling it. A
    total listed as projected is scored on SSA's outturn, held out; when it
    grows exactly as the outturn (here it holds the outturn itself), growth
    cannot say whether it is an exact forecast or a mislabelled outturn, so
    the row is flagged for its provenance in the report and the Markdown."""
    _write_base(tmp_path / "base.h5", year=2024)
    _write_trustees(tmp_path / "population.csv")
    _register_trustees(monkeypatch, tmp_path / "population.csv", report_year=2024)
    series = {
        "source": "SSA OACT Table 4.A3",
        "totals": {"oasdi": {"2024": 1_471_373e6, "2025": 1_596_519e6}},
        "column_series": {column: "oasdi" for column in us.SOCIAL_SECURITY_COLUMNS},
        "series_ids": {"oasdi": us.SSA_PAYMENTS_SERIES},
    }
    path = tmp_path / "series.json"
    arguments = [
        "--base-h5",
        str(tmp_path / "base.h5"),
        "--base-year",
        "2024",
        "--target-year",
        "2025",
        "--demographics",
        str(tmp_path / "population.csv"),
        "--vintage",
        "forecast",
        "--series",
        str(path),
        "--methods",
        "uniform_per_capita,static_aging",
        "--quantities",
        "ssa_oasdi_benefit_payments",
        "--output-dir",
        str(tmp_path / "out"),
    ]
    path.write_text(json.dumps(series))
    with pytest.raises(BackcastInputError, match=r"leaves out \['oasdi'\]"):
        us.main(arguments)
    assert not (tmp_path / "out").exists()
    path.write_text(json.dumps({**series, "projected_inputs": ["oasdi"]}))
    us.main(arguments)
    report = json.loads((tmp_path / "out" / "backcast.json").read_text())
    rows = [
        row
        for row in report["rows"]
        if row["quantity"] == "ssa_oasdi_benefit_payments" and row["metric"] == AMOUNT
    ]
    assert {row["method"] for row in rows} == {"uniform_per_capita", "static_aging"}
    for row in rows:
        assert row["role"] == HELD_OUT
        assert row["same_growth_other_kind"]
    markdown = (tmp_path / "out" / "backcast.md").read_text()
    assert "growing as an input of the other kind" in markdown
    # A total_columns declaration reaches the run: declared to measure
    # retirement alone, the total's statistic is not the payments row, which
    # is then another statistic, neither fitted nor flagged.
    path.write_text(
        json.dumps(
            {
                **series,
                "projected_inputs": ["oasdi"],
                "total_columns": {"oasdi": ["social_security_retirement"]},
            }
        )
    )
    us.main([*arguments[:-1], str(tmp_path / "declared")])
    report = json.loads((tmp_path / "declared" / "backcast.json").read_text())
    assert report["input_series"]["total_columns"] == {
        "oasdi": ["social_security_retirement"]
    }
    for row in report["rows"]:
        if row["quantity"] == "ssa_oasdi_benefit_payments" and row["metric"] == AMOUNT:
            assert row["role"] == HELD_OUT
            assert not row["same_growth_other_kind"]


def test_quantities_the_base_frame_measures_at_zero_are_skipped(tmp_path):
    """A zero base has no growth to score; the default run skips it with its
    reason instead of failing every other quantity. So does a base whose
    amount the harness cannot measure at full precision (benefits of 1e-323,
    whose weighted products round below a float's normal range), with the
    average, which reads that amount, named beside it."""
    years = (BASE, TARGET)
    actuals = us.us_actuals(years)
    quantity = us.us_quantity("fns_snap_households")
    _write_base(tmp_path / "base.h5")
    frame = us.read_us_base_frame(tmp_path / "base.h5", BASE)
    assert us._skip_reason(frame, quantity, actuals, years) is None
    _write_base(tmp_path / "empty.h5", snap=0.0)
    empty = us.read_us_base_frame(tmp_path / "empty.h5", BASE)
    assert us._skip_reason(empty, quantity, actuals, years) == (
        "the base frame has no positive count, amount, average"
    )
    _write_base(tmp_path / "tiny.h5", snap=1e-323)
    tiny = us.read_us_base_frame(tmp_path / "tiny.h5", BASE)
    assert us._skip_reason(tiny, quantity, actuals, years) == (
        "the base frame's amount is not measured to 1e-12 (for amount, average)"
    )


def test_every_us_count_of_cells_selects_several_census_cells():
    """Every US quantity with a count margin sums several Census cells in
    every year, so holding out a count of one fitted cell changes no US
    row's role."""
    demographics = us.census_demographics(
        us.census_population(us.read_capture(us.CENSUS_CAPTURE))
    )
    counted = [q for q in us.US_QUANTITIES if q.count_margin]
    assert counted
    for quantity in counted:
        for year in us.CENSUS_YEARS:
            cells = _selected_cells(demographics, quantity, year)
            assert len(cells) > 1, (quantity.name, year, cells)


def test_soi_actuals_read_numbers_as_the_file_writes_them(tmp_path):
    """The round-16 review's first finding. The Chronicle reader parsed JSON
    numbers as floats, so wage counts and amounts of 3e-324 and 7e-324 both
    read as 5e-324 and grew by 1, not 7/3, in a file of another digest. It
    now reads them as decimals, as the series reader does, and the actual
    refuses them by name; a repeated key in a row is refused too."""
    rows = [
        _soi_row(2022, "wages_salaries_returns", "LOW", "k1"),
        _soi_row(2022, "wages_salaries_amount", "LOW", "k2"),
        _soi_row(2023, "wages_salaries_returns", "HIGH", "k3"),
        _soi_row(2023, "wages_salaries_amount", "HIGH", "k4"),
    ]
    path = tmp_path / "consumer_facts.jsonl"
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
        .replace('"LOW"', "3e-324")
        .replace('"HIGH"', "7e-324")
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(BackcastInputError, match="not a real number a float can hold"):
        us.chronicle_soi_actuals(path, years=(2022, 2023), expected_sha256=digest)
    row = json.dumps(_soi_row(2022, "wages_salaries_returns", 1.0, "k1"))
    path.write_text(row[:-1] + ', "value": 2.0}\n')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(BackcastInputError, match="repeats the key 'value'"):
        us.chronicle_soi_actuals(path, years=(2022,), expected_sha256=digest)


def test_the_base_reader_takes_only_an_integer_year(tmp_path):
    """The round-16 review's tenth finding: a duration of 2023 ticks, or
    2023.5, read as the base year 2023 when called directly."""
    _write_base(tmp_path / "base.h5")
    for year in (np.timedelta64(BASE, "ns"), BASE + 0.5, float(BASE), True):
        with pytest.raises(BackcastInputError, match="base year must be an integer"):
            us.read_us_base_frame(tmp_path / "base.h5", year)
    frame = us.read_us_base_frame(tmp_path / "base.h5", np.int64(BASE))
    assert frame.metadata["time_period"] == BASE


def test_parsers_read_numbers_as_the_file_writes_them():
    """The round-17 review's fourth finding. The Census, FNS and CBO parsers
    are public and take any bytes or text, and each read a value through a
    float first, so 3e-324 and 7e-324 both became 5e-324 before any check.
    Census codes and counts are now read as whole numbers from their digits,
    CBO tokens as the decimals they write, and FNS totals as numbers of at
    least one."""
    import openpyxl

    tiny = "0." + "0" * 323 + "3"
    data = us.read_capture(us.CENSUS_CAPTURE)
    table = pd.read_csv(io.BytesIO(data), dtype=str)
    for column, value in (
        ("POPESTIMATE2024", tiny),
        ("POPESTIMATE2024", "3e-324"),
        ("POPESTIMATE2024", ""),
        ("POPESTIMATE2024", str(2**53)),
        ("AGE", "4e1"),
    ):
        changed = table.copy()
        changed.loc[0, column] = value
        with pytest.raises(BackcastInputError, match="The Census file has a"):
            us.census_population(changed.to_csv(index=False).encode())
    # A whole number written with a zero fraction reads as the number.
    written = table.assign(AGE=table["AGE"] + ".0")
    assert us.census_population(written.to_csv(index=False).encode()).equals(
        us.census_population(data)
    )

    captures = us.load_captures()
    oasi, _ = us._cbo_rendering(us.CBO_OASI_CAPTURE, captures)
    di, _ = us._cbo_rendering(us.CBO_DI_CAPTURE, captures)
    with pytest.raises(BackcastInputError, match=r"hold to one part in 2\*\*53"):
        us.cbo_beneficiaries(oasi.replace("62,461", tiny, 1), di)

    workbook = openpyxl.load_workbook(io.BytesIO(us.read_capture("fns_snap_FY24.xlsx")))
    rows = workbook["US Summary"].iter_rows()
    total = next(row for row in rows if str(row[0].value).strip() == "Total")
    for value in (3e-324, 0.5, "1,000", None, True):
        total[1].value = value
        buffer = io.BytesIO()
        workbook.save(buffer)
        with pytest.raises(BackcastInputError, match="Total row's households is"):
            us.fns_snap_summary(buffer.getvalue(), 2024)


def test_us_readers_read_years_and_digits_as_written():
    """The round-18 verify pass's contract-06 and contract-13. The US
    readers read a caller's years through int(), so 2023.0, True and a
    duration of 2023 years each read as a year; and a number token's commas
    were dropped wherever they stood, so "1,2345" read as 12345. A year is
    now read only as an integer, before any file is read, and digits only
    as a publication groups them: in threes, or not at all."""
    for call in (
        lambda: us.chronicle_soi_actuals("/nonexistent.jsonl", years=[True, 2024]),
        lambda: us.us_actuals([2023.0, 2024]),
        lambda: us.engine_outturn_identities(
            None, None, (np.timedelta64(2023, "Y"), 2024)
        ),
    ):
        with pytest.raises(BackcastInputError, match="years must be integers"):
            call()

    class Year(int):
        pass

    with pytest.raises(BackcastInputError, match=r"2023 \(a Year\)"):
        us.us_actuals([Year(2023), 2024])
    with pytest.raises(BackcastInputError, match="a base year and a later target"):
        us.engine_outturn_identities(None, None, (2023,))
    with pytest.raises(BackcastInputError, match="Base and target years must be"):
        us.run_us_backcast(
            None,
            base_year=2023.0,
            target_year=2024,
            methods=(),
            inputs=None,
            actuals=None,
        )
    assert us._whole_number("$1,234", "x") == 1234
    assert us._whole_number("-1234", "x") == -1234
    assert us._CBO_VALUE.fullmatch("-1,234.5")
    for text in ("1,2345", "12,34", "1,,234", ",123"):
        with pytest.raises(BackcastInputError, match="not a whole number"):
            us._whole_number(text, "x")
        assert us._CBO_VALUE.fullmatch(text) is None


def test_a_file_changed_while_it_is_read_is_refused(tmp_path):
    """The round-18 verify pass's contract-08. The base frame and a
    Trustees population file are each read more than once (the Trustees
    file by its check and again by the projection). Each is hashed before
    the first read and checked after the last; a change is refused."""
    path = tmp_path / "input.bin"
    path.write_bytes(b"first")
    digest = hashlib.sha256(b"first").hexdigest()
    us._require_unchanged(path, digest)
    path.write_bytes(b"second")
    with pytest.raises(BackcastInputError, match="changed while it was read"):
        us._require_unchanged(path, digest)


def test_us_entry_points_read_names_digests_and_numbers_as_written(tmp_path):
    """The round-18 review and the round-19 table. A quantity name chose its
    quantity through its own comparison; a Chronicle digest that said it
    equalled every digest passed any file; an engine series identifier that
    denied its prefix stayed a projection; series inputs, captures, the
    engine version, quantity names and argv were taken as given; and a
    variant's 3e-324 and 7e-324 both read as 5e-324."""

    class Agrees(str):
        def __eq__(self, other):
            return True

        def __ne__(self, other):
            return False

        __hash__ = str.__hash__

    class Hides(str):
        def startswith(self, *args):
            return False

    assert us.us_quantity(Agrees("soi_wages")).name == "soi_wages"
    with pytest.raises(BackcastInputError, match="A US quantity name is a string"):
        us.us_quantity(5)
    with pytest.raises(BackcastInputError, match="not one string"):
        us.run_us_backcast(
            None,
            base_year=2022,
            target_year=2023,
            methods=(),
            inputs=None,
            actuals=ActualSet([]),
            quantities="soi_wages",
        )

    facts = tmp_path / "facts.jsonl"
    facts.write_text("")
    for given in (Agrees("0" * 64), ""):
        with pytest.raises(BackcastInputError, match="sha256"):
            us.chronicle_soi_actuals(facts, years=(2022,), expected_sha256=given)

    years = (2020, 2021)
    hidden = us.SeriesInputs(
        series=SeriesProjection(totals={"wages": {2020: 1.0, 2021: 1.1}}),
        column_series={"employment_income_before_lsr": "wages"},
        series_ids={"wages": Hides(us.ENGINE_SERIES_PREFIX + "wages")},
        source="synthetic engine",
        projected_inputs=frozenset({"wages"}),
    )
    with pytest.raises(BackcastInputError, match="not in ENGINE_OUTTURNS"):
        us.engine_outturn_identities(
            hidden, ActualSet([]), years, [], engine_version="9.9.9"
        )
    plain = replace(hidden, series_ids={"wages": us.ENGINE_SERIES_PREFIX + "wages"})
    with pytest.raises(BackcastInputError, match="engine_version is a string"):
        us.engine_outturn_identities(plain, ActualSet([]), years, [], engine_version=5)
    with pytest.raises(BackcastInputError, match="must be a SeriesInputs"):
        us.engine_outturn_identities(object(), ActualSet([]), years, [])
    with pytest.raises(BackcastInputError, match="not a Quantity"):
        us.engine_outturn_identities(
            plain, ActualSet([]), years, ["soi_wages"], engine_version="9.9.9"
        )

    captures = us.load_captures()
    read = us._read_captures({Agrees(n): c for n, c in captures.items()})
    assert read == captures
    assert all(type(name) is str for name in read)
    name, capture = next((n, c) for n, c in captures.items() if not c.rendered_from)
    with pytest.raises(BackcastInputError, match="malformed sha256"):
        us._read_captures({name: replace(capture, sha256="0")})
    with pytest.raises(BackcastInputError, match="maps names to Capture entries"):
        us.us_actuals((2022,), captures={name: "bytes"})

    assert us._option_value("0.5") == 0.5
    assert us._option_value("[0.1, 2]") == [0.1, 2]
    assert us._option_value("chi_square") == "chi_square"
    with pytest.raises(BackcastInputError, match="rounded below its normal range"):
        us._option_value("3e-324")
    with pytest.raises(BackcastInputError, match="argv holds a value that is not a"):
        us.main(["--base-year", 2023])


def test_us_paths_are_read_once_as_characters(tmp_path):
    """The round-19 review. read_us_base_frame opened str(path), so a string
    type whose characters named one H5 could open another through its own
    __str__. Each path is now read once, as its characters."""
    _write_base(tmp_path / "named.h5")
    _write_base(tmp_path / "other.h5", year=2022)
    elsewhere = str(tmp_path / "other.h5")

    class Elsewhere(str):
        def __str__(self):
            return elsewhere

        def __fspath__(self):
            return elsewhere

    frame = us.read_us_base_frame(Elsewhere(str(tmp_path / "named.h5")), BASE)
    assert frame.metadata["time_period"] == BASE
    with pytest.raises(BackcastInputError, match="is a text path, not"):
        us.read_us_base_frame(str(tmp_path / "named.h5").encode(), BASE)
    with pytest.raises(BackcastInputError, match="The base H5 is a path, not"):
        us.read_us_base_frame(5, BASE)


def test_ages_are_read_exactly_before_the_age_cells():
    """The round-20 review's fifth finding. ``with_age_cells`` took
    ``Decimal("17.9999999999999999999")`` to cell 18: the builder's
    ``age_cells`` reads ages as floats before checking that each is whole.
    Each age is now read by its exact value, must be whole and nonnegative,
    and is capped at 85 before the builder reads it, so an age past a
    float's integers (2**63, 1e300) is 85 and over, not an overflow."""
    from decimal import Decimal
    from fractions import Fraction

    from microcosm.frame import EntitySchema, Frame, WeightKind, Weights

    def aged(ages):
        n = len(ages)
        ids = np.arange(n, dtype="int64")
        person = pd.DataFrame(
            {"person_id": ids, "person_household_id": ids, "age": ages}
        )
        return Frame(
            {"person": person, "household": pd.DataFrame({"household_id": ids})},
            EntitySchema(group_entities=("household",)),
            {"household": Weights(values=np.ones(n), kind=WeightKind.CALIBRATED)},
        )

    for bad in (
        pd.Series([Decimal("17.9999999999999999999")], dtype=object),
        pd.Series([True], dtype=object),
        np.array([True]),
        np.array([17.5]),
        np.array([-1]),
        pd.Series([np.nan]),
        pd.Series([None], dtype=object),
        pd.Series(["18"], dtype=object),
        pd.array([18, None], dtype="Int64"),
        np.array([0], dtype="m8[ns]"),
    ):
        with pytest.raises(BackcastInputError, match="age"):
            us.with_age_cells(aged(bad))

    def cells(ages):
        return us.with_age_cells(aged(ages)).person[us.AGE_CELL_COLUMN].tolist()

    given = [Decimal("17"), Fraction(18), 82, np.uint64(2**63), 1e300, np.float32(84)]
    assert cells(pd.Series(given, dtype=object)) == [17, 18, 80, 85, 85, 80]
    assert cells(np.array([0, 79, 80, 84, 85, 2**63], dtype=np.uint64)) == [
        0,
        79,
        80,
        80,
        85,
        85,
    ]
    assert cells(np.array([17.0, 1e300])) == [17, 85]
    assert cells(pd.array([18, 90], dtype="Int64")) == [18, 85]
