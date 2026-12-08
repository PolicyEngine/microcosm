"""The US scorecard for the static-aging backcast harness.

Captures are checked against their committed digests and parsed values
against figures transcribed from the publications. The command line runs end
to end on a small synthetic US base H5; nothing here reads a release file or
runs the engine.
"""

from __future__ import annotations

import hashlib
import inspect
import io
import json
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
    HELD_OUT,
    TARGETED,
    BackcastInputError,
)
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
        assert capture.retrieved == "2026-12-07"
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


def test_snapshot_2024_matches_the_holdout_constants():
    """Two transcriptions of one table: the parser's and the holdout's."""
    rows = us.ssa_snapshot_table_2(
        us.read_capture("ssa_stat_snapshot_2024-12.html"), 2024
    )
    assert rows["total"][0] == SSA_SNAPSHOT_2024_12_TABLE_2_TOTAL
    for labels in SSA_SNAPSHOT_2024_12_TABLE_2_BY_COMPONENT.values():
        assert {label: rows[label][0] for label in labels} == dict(labels)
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
    outlays = us.cbo_social_security_outlays(us.read_capture(us.CBO_BUDGET_CAPTURE))
    assert {year: outlays[year] for year in (2023, 2024, 2025)} == {
        2023: 1_347.961,
        2024: 1_454.382,
        2025: 1_575.309,
    }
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
    cbo = actuals.get("cbo_social_security_outlays", 2024)
    assert cbo.period == "fiscal_year"
    assert cbo.series == us.CBO_OUTLAYS_SERIES
    assert (
        actuals.get("ssa_oasdi_benefit_payments", 2024).series == us.SSA_PAYMENTS_SERIES
    )
    assert actuals.get("census_population_total", 2024).series == us.CENSUS_SERIES
    assert cbo.values[AMOUNT] == pytest.approx(1_454.382e9)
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


def _write_base(path: Path, *, year: int = BASE, extra_weight: bool = False) -> None:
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
    tables["household"]["household_weight"] = rng.uniform(1e6, 3e6, n)
    tables["spm_unit"]["snap"] = np.where(rng.random(n) < 0.15, 4_000.0, 0.0)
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
    assert report["skipped_quantities"] == [
        {
            "quantity": "soi_wages",
            "reason": "the base frame has no column 'employment_income_before_lsr'",
        }
    ]
    digest = hashlib.sha256((root / "base.h5").read_bytes()).hexdigest()
    assert report["base"] == {
        "path": str(root / "base.h5"),
        "sha256": digest,
        "year": BASE,
    }
    assert set(report["captures"]) == set(us.load_captures())
    assert "## Quantities not scored" in markdown
    assert "`soi_wages`" in markdown
    assert report["input_series"] == {
        "demographics": us.CENSUS_SERIES,
        "population": us.CENSUS_SERIES,
        "totals": {"oasdi": us.SSA_PAYMENTS_SERIES},
        "indices": [],
    }


def test_cli_roles_follow_what_each_method_fits(cli_report):
    _, report, _ = cli_report
    # Static aging fits Census cells; uniform growth fits only the total.
    assert (
        _rows(report, "static_aging", "census_population_65_plus_female", COUNT)["role"]
        == TARGETED
    )
    assert (
        _rows(report, "uniform_per_capita", "census_population_65_plus_female", COUNT)[
            "role"
        ]
        == HELD_OUT
    )
    total = _rows(report, "uniform_per_capita", "census_population_total", COUNT)
    assert total["role"] == TARGETED
    assert total["growth_ratio"] == pytest.approx(1.0)
    # Every Social Security column follows SSA's calendar-year payments. The
    # sum of all four, scored against those payments, is fitted under
    # per-capita growth and static aging. CBO's fiscal-year outlays of the
    # same benefits are another series, so they stay held out; each type's
    # amount only inherits the total's growth, so it is held out too.
    for method in ("uniform_per_capita", "static_aging"):
        payments = _rows(report, method, "ssa_oasdi_benefit_payments", AMOUNT)
        assert payments["role"] == TARGETED
        assert payments["series"] == us.SSA_PAYMENTS_SERIES
        outlays = _rows(report, method, "cbo_social_security_outlays", AMOUNT)
        assert outlays["role"] == HELD_OUT
        assert outlays["series"] == us.CBO_OUTLAYS_SERIES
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
    with pytest.raises(BackcastInputError, match="Unknown method"):
        us.us_methods(["raking"])
    with pytest.raises(BackcastInputError, match="NAME:key=value"):
        us.us_methods([], ["tight"])
    with pytest.raises(BackcastInputError, match="not key=value"):
        us.us_methods([], ["tight:max_weight_ratio"])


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


SS_PATH = "calibration.gov.irs.soi.social_security"
POPULATION_PATH = "calibration.gov.census.populations.total"
#: The pinned policyengine-us 2.145.3 population parameter
#: (calibration/gov/census/populations/total.yaml, CBO's Demographic Outlook).
ENGINE_POPULATION = {2023: 342_835_000.0, 2024: 346_588_000.0, 2025: 349_806_000.0}


def _fake_engine(monkeypatch, calls=None):
    def engine_parameters(columns, years):
        if calls is not None:
            calls.append(tuple(years))
        return (
            {SS_PATH: {year: 1.0e12 * 1.05 ** (year - 2023) for year in years}},
            {},
            {column: SS_PATH for column in us.SOCIAL_SECURITY_COLUMNS},
            (POPULATION_PATH, {year: ENGINE_POPULATION[year] for year in years}),
        )

    monkeypatch.setattr(us, "_engine_parameters", engine_parameters)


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


def test_static_aging_settings_are_the_annual_builders():
    from microcosm.build.us_annual_static_aging import build_annual_static_aging

    defaults = inspect.signature(build_annual_static_aging).parameters
    for key in ("epochs", "seed", "max_weight_ratio"):
        assert us.STATIC_AGING_SETTINGS[key] == defaults[key].default
