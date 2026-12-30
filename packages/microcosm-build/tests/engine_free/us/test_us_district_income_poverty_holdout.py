"""The held-out district income and poverty check of microcosm#1673.

Engine-free: the figures come from hand-made households, from the issue's own
table of 30 districts, and from a fake engine whose rows come back reversed.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.congressional_district_vintage import (
    CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR,
    load_congressional_district_vintage_crosswalk,
    packaged_congressional_district_vintage_crosswalk_path,
)
from microcosm.build.us_runtime.district_income_poverty_holdout import (
    ACS_DISTRICT_REFERENCE_RESOURCE,
    CHILD_POVERTY,
    DISTRICT_HOUSEHOLD_COLUMNS,
    DISTRICT_MEASURES,
    MEDIAN_INCOME,
    POVERTY,
    _deviations,
    acs_district_reference,
    district_code,
    district_comparison,
    district_income_poverty_holdout_payload,
    district_measures,
)
from test_support.microcosm_build.us_county_files import (
    FakeDataset,
    FakeMicrosimulation,
    expected_household_values,
    load_tool,
    population_tables,
    write_population_h5,
)

#: microcosm#1673's table: SPM poverty, ACS poverty, child SPM, ACS child (all
#: percent), median market income, ACS median income ($ thousands), and the
#: issue's verdict. Model figures are for 2026, from the September 2026 file.
ISSUE_DISTRICTS = """
0407 14.5 17.2 14.7 21.9 66 61 plausible
0612 38.8 11.5 67.5 9.7 117 111 implausible
0621 9.9 21.5 16.0 30.4 106 66 implausible
0634 43.2 19.0 52.8 24.2 68 64 implausible
1220 45.5 14.7 69.5 20.8 54 70 implausible
1222 20.2 11.4 26.6 15.2 97 83 implausible
1227 18.5 13.0 12.9 14.6 134 82 implausible
1228 26.0 12.4 17.7 17.9 37 84 implausible
1305 30.4 15.6 34.2 19.4 97 81 plausible
1902 1.1 10.3 1.6 12.7 79 75 implausible
1707 11.4 17.1 17.1 24.5 99 90 plausible
1709 36.4 10.9 80.0 12.5 71 90 implausible
2105 12.9 24.3 25.7 28.6 65 47 plausible
2408 18.4 7.2 29.1 8.2 135 146 implausible
2604 1.1 11.4 1.1 12.3 93 74 implausible
2613 10.2 27.2 16.0 41.8 56 51 implausible
2802 11.1 23.6 16.5 37.3 42 47 implausible
3407 15.8 5.2 9.5 4.5 99 133 plausible
3502 18.5 18.6 18.3 25.7 51 61 plausible
3612 27.5 8.2 7.1 3.4 80 153 implausible
3615 44.1 30.7 31.8 40.8 54 45 plausible
3621 4.0 14.6 3.2 20.0 45 70 implausible
3901 2.8 14.2 6.0 18.9 129 82 implausible
3911 5.0 19.9 9.9 30.8 85 56 implausible
4803 3.2 6.0 4.7 6.2 104 125 plausible
4829 10.5 24.2 14.6 34.0 67 54 plausible
4834 7.5 24.4 5.4 33.6 50 54 implausible
5111 8.1 5.7 14.4 5.7 123 158 plausible
5000 8.6 9.0 10.3 9.1 83 83 plausible
5401 11.7 17.7 14.5 23.5 70 57 plausible
"""
#: Implausible in the issue on SNAP alone, which this check leaves to
#: microcosm#240 and #292.
SNAP_ONLY_VERDICTS = {"1222", "3621"}


def _issue_table() -> tuple[pd.DataFrame, pd.DataFrame, set[str]]:
    rows = [line.split() for line in ISSUE_DISTRICTS.split("\n") if line]
    index = [row[0] for row in rows]
    number = np.asarray([row[1:7] for row in rows], dtype=np.float64)
    model = pd.DataFrame(
        {
            MEDIAN_INCOME: number[:, 4] * 1_000,
            POVERTY: number[:, 0] / 100,
            CHILD_POVERTY: number[:, 2] / 100,
        },
        index=index,
    )
    acs = pd.DataFrame(
        {
            MEDIAN_INCOME: number[:, 5] * 1_000,
            POVERTY: number[:, 1] / 100,
            CHILD_POVERTY: number[:, 3] / 100,
        },
        index=index,
    )
    return model, acs, {row[0] for row in rows if row[7] == "implausible"}


def test_the_issues_districts_give_the_issues_correlations_and_verdicts() -> None:
    model, acs, implausible = _issue_table()
    result = district_comparison(model, acs)
    pearson = {name: row["pearson"] for name, row in result["measures"].items()}
    assert pearson[POVERTY] == pytest.approx(0.08, abs=0.005)
    assert pearson[CHILD_POVERTY] == pytest.approx(-0.02, abs=0.005)
    assert pearson[MEDIAN_INCOME] == pytest.approx(0.61, abs=0.01)
    assert set(result["wide_misses"]["districts"]) == implausible - SNAP_ONLY_VERDICTS


def test_the_packaged_acs_table_holds_the_issues_acs_figures() -> None:
    _, issue, _ = _issue_table()
    packaged = acs_district_reference().loc[issue.index]
    assert (packaged[MEDIAN_INCOME] - issue[MEDIAN_INCOME]).abs().max() <= 500
    for name in (POVERTY, CHILD_POVERTY):
        # Census Reporter's rounding is up to 0.06 points from the counts'.
        assert (packaged[name] - issue[name]).abs().max() <= 0.0006


def test_the_packaged_acs_table_is_the_provenance_files_on_the_current_plan() -> None:
    data = files("microcosm.build.us_runtime.data")
    content = data.joinpath(ACS_DISTRICT_REFERENCE_RESOURCE).read_bytes()
    provenance = json.loads(
        data.joinpath(f"{ACS_DISTRICT_REFERENCE_RESOURCE}.provenance.json").read_text()
    )
    table = acs_district_reference()
    digest = hashlib.sha256(content).hexdigest()
    assert provenance["csv_sha256"] == table.attrs["sha256"] == digest
    assert provenance["districts"] == len(table) == 436
    crosswalk = load_congressional_district_vintage_crosswalk(
        packaged_congressional_district_vintage_crosswalk_path("118th_congress")
    )
    current = crosswalk["target_geography_id"].str.removeprefix("5001900US")
    assert set(table.index) == set(current)


@pytest.mark.parametrize(
    ("value", "code"),
    [(601, "0601"), ("0601", "0601"), (1198, "1100"), (200.0, "0200")],
)
def test_district_codes_are_microcosms(value, code) -> None:
    assert district_code(value) == code


@pytest.mark.parametrize("value", [np.nan, 0, 601.5, 10_000, -601, 298])
def test_a_value_that_is_no_district_is_refused(value) -> None:
    with pytest.raises(ValueError):
        district_code(value)


def _households(**changes) -> pd.DataFrame:
    """Two districts of Alabama and one of Vermont, four households in 0101."""
    table = {
        "district": [101, 101, 101, 101, 102, 5000],
        "weight": [1.0, 4.0, 2.0, 50.0, 3.0, 2.0],
        "group_quarters": [False, False, False, True, False, False],
        "market_income": [10_000.0, 90_000.0, 40_000.0, 5.0, 70_000.0, 60_000.0],
        "people": [1, 3, 2, 0, 0, 2],
        "poor_people": [1, 0, 2, 0, 0, 0],
        "children": [0, 1, 1, 0, 0, 0],
        "poor_children": [0, 0, 1, 0, 0, 0],
    }
    return pd.DataFrame({**table, **changes})


def test_district_measures_weigh_households_and_people() -> None:
    result = district_measures(_households())
    row = result.loc["0101"]
    # The group-quarters household, half a hundred in weight, counts nowhere.
    assert row["households"] == 3
    assert row["effective_households"] == pytest.approx(7**2 / (1 + 4 + 16))
    # By income: weights 1, 2, 4; half of 7 is reached at 90,000.
    assert row[MEDIAN_INCOME] == 90_000
    assert row[POVERTY] == pytest.approx((1 * 1 + 2 * 2) / (1 + 4 * 3 + 2 * 2))
    assert row[CHILD_POVERTY] == pytest.approx(2 / (4 + 2))
    # Nobody in 0102 has a poverty indicator, and Vermont has no child.
    assert np.isnan(result.at["0102", POVERTY])
    assert result.at["5000", POVERTY] == 0
    assert np.isnan(result.at["5000", CHILD_POVERTY])


def test_group_quarters_in_the_spm_universe_count_for_poverty_only() -> None:
    """The ASEC's group quarters: people, but no household for the median."""
    result = district_measures(
        _households(people=[1, 3, 2, 1, 0, 2], poor_people=[1, 0, 2, 1, 0, 0])
    ).loc["0101"]
    assert result["households"] == 3
    assert result["effective_households"] == pytest.approx(7**2 / (1 + 4 + 16))
    assert result[MEDIAN_INCOME] == 90_000
    assert result[POVERTY] == pytest.approx((1 + 2 * 2 + 50) / (1 + 4 * 3 + 2 * 2 + 50))


def test_a_median_at_an_exact_tie_is_the_lower_one() -> None:
    """0.1 + 0.5 is half of the four weights, which add to a little over 1.2."""
    rows = pd.DataFrame(
        {
            **dict.fromkeys(DISTRICT_HOUSEHOLD_COLUMNS, [0] * 4),
            "district": [101] * 4,
            "weight": [0.1, 0.5, 0.5, 0.1],
            "market_income": [10.0, 20.0, 30.0, 40.0],
        }
    )
    assert district_measures(rows).at["0101", MEDIAN_INCOME] == 20


@pytest.mark.parametrize(
    ("weights", "median"),
    [
        # A running sum of 3.2 is 3e-8 over one half after 50,000 rows.
        ([3.2] * 100_000, 1.0),
        ([1.0, 1.0 + 2.0**-40], 2.0),
        ([1.0 + 2.0**-40, 1.0], 1.0),
        # Equal but for a weight too small to show in either sum.
        ([1.0, 1.0, 2.0**-60], 2.0),
        ([0.0, 1.0, 1.0, 0.0], 1.0),
    ],
)
def test_the_exact_weights_decide_a_median_near_a_tie(weights, median) -> None:
    n = len(weights)
    income = np.where(np.arange(n) < n / 2, 1.0, 2.0)
    if n == 3:
        income = np.asarray([1.0, 2.0, 3.0])
    rows = pd.DataFrame(
        {
            **dict.fromkeys(DISTRICT_HOUSEHOLD_COLUMNS, np.zeros(n)),
            "district": 101,
            "weight": weights,
            "market_income": income,
        }
    )
    assert district_measures(rows).at["0101", MEDIAN_INCOME] == median


def test_weightless_households_give_no_figure() -> None:
    result = district_measures(_households(weight=[0.0] * 6))
    assert (result["effective_households"] == 0).all()
    assert result[list(DISTRICT_MEASURES)].isna().all(axis=None)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"weight": [1.0, 2.0, np.nan, 1.0, 1.0, 1.0]}, "finite"),
        ({"weight": [1.0, 2.0, -1.0, 1.0, 1.0, 1.0]}, "finite"),
        ({"market_income": [np.inf, 1.0, 1.0, 1.0, 1.0, 1.0]}, "finite"),
        ({"district": [101, 101, None, 101, 102, 5000]}, "every household"),
    ],
)
def test_unusable_households_are_refused(changes, message) -> None:
    with pytest.raises(ValueError, match=message):
        district_measures(_households(**changes))


def test_a_number_that_is_no_district_of_the_acs_table_is_refused() -> None:
    model = district_measures(_households(district=[101, 101, 101, 101, 199, 5000]))
    with pytest.raises(ValueError, match="0199"):
        district_comparison(model, acs_district_reference())


def _measures(codes, values) -> pd.DataFrame:
    return pd.DataFrame({name: values for name in DISTRICT_MEASURES}, index=codes)


def test_within_state_correlation_ignores_differences_between_states() -> None:
    """State levels agree and the districts inside each state are reversed."""
    codes = ["0101", "0102", "0601", "0602", "5000"]
    acs = _measures(codes, [0.10, 0.12, 0.30, 0.32, 0.50])
    model = _measures(codes, [0.12, 0.10, 0.32, 0.30, 0.50])
    result = district_comparison(model, acs)["measures"][POVERTY]
    assert result["districts"] == 5
    assert result["pearson"] > 0.99
    assert result["within_state_pearson"] == pytest.approx(-1.0)


def test_correlations_by_hand_with_tied_ranks() -> None:
    """Deviations (-1.5, -.5, -.5, 2.5) and (-.5, -1.5, 1.5, .5)."""
    codes = ["0101", "0102", "0601", "0602"]
    result = district_comparison(
        _measures(codes, [1.0, 2.0, 2.0, 5.0]), _measures(codes, [2.0, 1.0, 4.0, 3.0])
    )["measures"][POVERTY]
    assert result["pearson"] == pytest.approx(2 / 45**0.5)
    assert result["spearman"] == pytest.approx(1 / 10**0.5)
    assert result["within_state_pearson"] == pytest.approx(-2 / 5**0.5)


@pytest.mark.parametrize("value", [0.1, 0.5, 0.7])
def test_a_constant_or_missing_side_has_no_correlation(value) -> None:
    codes = ["0101", "0102", "0103"]
    acs = _measures(codes, [0.1, 0.2, 0.3])
    constant = _measures(codes, [value] * 3)
    for reference in (acs, _measures(codes, [0.2] * 3)):
        result = district_comparison(constant, reference)["measures"][POVERTY]
        assert result["pearson"] is None
        assert result["spearman"] is None
        assert result["within_state_pearson"] is None
    # Close isn't constant: these rise in even steps of under a trillionth.
    even = _measures(codes, [0.5 - 2.0**-42, 0.5, 0.5 + 2.0**-42])
    result = district_comparison(even, acs)["measures"][POVERTY]
    assert result["pearson"] == pytest.approx(1.0)
    assert result["within_state_pearson"] == pytest.approx(1.0)
    # Nor does a level all three share move it: these rise by 0, 1 and 3 in
    # their last digit, so the deviations are (-4, -1, 5) and (-1, 0, 1).
    last = _measures(codes, [0.5, 0.5 + 2.0**-53, 0.5 + 3 * 2.0**-53])
    result = district_comparison(last, acs)["measures"][POVERTY]
    assert result["pearson"] == pytest.approx(9 / 84**0.5)
    assert result["within_state_pearson"] == pytest.approx(9 / 84**0.5)
    # Nor does their type or their size: numbers whose differences don't fit
    # their own type, whole ones whose last digits don't fit a float, and
    # deviations whose squares don't fit a float.
    for rising in (
        np.array([-20_000, 0, 20_000], dtype=np.int16),
        np.array([-20_000, 20_000, 60_000], dtype=np.float16),
        np.array([-(2**62), 0, 2**62], dtype=np.int64),
        np.array([2**53, 2**53 + 1, 2**53 + 2], dtype=np.int64),
        np.array([2**60, 2**60 + 1, 2**60 + 2], dtype=np.uint64),
        pd.array([2**60, 2**60 + 1, 2**60 + 2], dtype="Int64"),
        np.array([-1e155, 0.0, 1e155]),
    ):
        result = district_comparison(_measures(codes, rising), acs)["measures"][POVERTY]
        assert result["pearson"] == pytest.approx(1.0)
        assert result["within_state_pearson"] == pytest.approx(1.0)
    for flags in (np.array([False, True, True]), pd.array([False, True, True])):
        result = district_comparison(_measures(codes, flags), acs)["measures"][POVERTY]
        assert result["pearson"] == pytest.approx(3**0.5 / 2)
    # A value that ACS lacks stays missing, in whole numbers too.
    gap = _measures(codes, pd.array([2**60, 2**60 + 1, None], dtype="Int64"))
    np.testing.assert_array_equal(_deviations(gap[POVERTY]), [-0.5, 0.5, np.nan])
    short = district_comparison(_measures(codes, [0.1, 0.2, np.nan]), acs)["measures"]
    assert short[POVERTY]["districts"] == 2
    assert short[POVERTY]["pearson"] is None


@pytest.mark.parametrize(
    ("model", "acs", "flagged"),
    [
        # Exactly 20 points of child poverty, as counts: 323,909 of 838,770
        # people against 31,231 of 167,754.
        ((60_000, 0.10, 323_909 / 838_770), (60_000, 0.10, 31_231 / 167_754), []),
        # Over 20 points by a hundredth of a billionth.
        (
            (60_000, 0.10, 36_482 / 94_471),
            (60_000, 0.10, 31_231 / 167_754),
            ["child_poverty_gap"],
        ),
        ((60_000, 0.10, 0.401), (60_000, 0.10, 0.2), ["child_poverty_gap"]),
        ((36_000, 0.10, 0.2), (60_000, 0.10, 0.2), []),
        ((90_000, 0.10, 0.2), (60_000, 0.10, 0.2), []),
        ((35_900, 0.10, 0.2), (60_000, 0.10, 0.2), ["income_ratio"]),
        ((90_100, 0.10, 0.2), (60_000, 0.10, 0.2), ["income_ratio"]),
        ((60_000, 0.03, 0.2), (60_000, 0.09, 0.2), []),
        ((60_000, 0.029, 0.2), (60_000, 0.09, 0.2), ["low_poverty"]),
        ((60_000, 0.029, 0.2), (60_000, 0.089, 0.2), []),
    ],
)
def test_a_wide_miss_is_past_its_limit_and_not_at_it(model, acs, flagged) -> None:
    def one(values) -> pd.DataFrame:
        return pd.DataFrame(
            [values], columns=[MEDIAN_INCOME, POVERTY, CHILD_POVERTY], index=["0101"]
        )

    found = district_comparison(one(model), one(acs))["wide_misses"]["by_condition"]
    assert [name for name, codes in found.items() if codes] == flagged


def test_the_report_covers_every_row_and_each_source() -> None:
    households = _households(source=["donor", "acs", "acs", "acs", "donor", "acs"])
    payload = district_income_poverty_holdout_payload(households, period=2024)
    json.dumps(payload, allow_nan=False)
    assert payload["enforced"] is False
    assert payload["used_for_calibration"] is False
    whole = payload["all"]
    assert whole["records"] == 6
    assert whole["households"] == 5
    assert whole["group_quarters_records_outside_the_median"] == 1
    assert whole["districts_with_records"] == 3
    assert len(whole["districts_without_households"]) == 433
    assert whole["by_district"]["0102"]["model"][POVERTY] is None
    assert set(payload["by_source"]) == {"acs", "donor"}
    acs_rows = payload["by_source"]["acs"]["by_district"]["0101"]
    assert acs_rows["households"] == 2
    assert acs_rows["model"][MEDIAN_INCOME] == 90_000


def _summary_file(table: str, rows: dict[str, dict[int, int]], cells: int) -> bytes:
    out = io.StringIO()
    names = [f"{table}_E{cell:03d}" for cell in range(1, cells + 1)]
    writer = csv.writer(out, delimiter="|", lineterminator="\n")
    writer.writerow(["GEO_ID", *names])
    for geography, values in rows.items():
        writer.writerow([geography, *(values.get(c, 0) for c in range(1, cells + 1))])
    return out.getvalue().encode()


def test_the_reference_builder_reads_the_census_summary_files() -> None:
    tool = load_tool("build_us_district_income_poverty_reference")
    # 5 below poverty: a boy of 16, a girl under 5 and 3 men. 4 above: a girl
    # of 16 and 3 women.
    counts = {1: 9, 2: 5, 31: 4, 9: 1, 18: 1, 10: 3, 52: 1, 53: 3}
    geographies = ["0100000US", "5001900US0101", "5001900US1198", "5001900US7298"]
    median = _summary_file("B19013", {g: {1: 50_000} for g in geographies}, 1)
    poverty = _summary_file("B17001", {g: counts for g in geographies}, 59)
    assert tool.reference_csv(median, poverty, districts=2).splitlines() == [
        ",".join(tool.COLUMNS),
        "0101,50000,9,5,3,2",
        "1100,50000,9,5,3,2",
    ]
    broken = _summary_file("B17001", {g: {**counts, 1: 10} for g in geographies}, 59)
    with pytest.raises(SystemExit, match="do not add up"):
        tool.reference_csv(median, broken, districts=2)
    with pytest.raises(SystemExit, match="2 districts, not 436"):
        tool.reference_csv(median, poverty)

    # Both files without a district, a district twice, a withheld estimate, a
    # column twice.
    lines = median.splitlines(keepends=True)
    others = poverty.splitlines(keepends=True)
    with pytest.raises(SystemExit, match="1 districts, not 2"):
        tool.reference_csv(b"".join(lines[:3]), b"".join(others[:3]), districts=2)
    with pytest.raises(SystemExit, match="0101 stands twice"):
        tool.reference_csv(median + lines[2], poverty, districts=2)
    withheld = median.replace(b"US0101|50000", b"US0101|-666666666")
    with pytest.raises(SystemExit, match="0101's median household income"):
        tool.reference_csv(withheld, poverty, districts=2)
    twice = median.replace(b"GEO_ID|B19013_E001", b"GEO_ID|B19013_E001|B19013_E001")
    with pytest.raises(SystemExit, match="column stands twice"):
        tool.reference_csv(twice, poverty, districts=2)


def test_the_reference_builder_takes_only_the_two_files_it_names(tmp_path) -> None:
    tool = load_tool("build_us_district_income_poverty_reference")
    provenance = json.loads(
        files("microcosm.build.us_runtime.data")
        .joinpath(f"{ACS_DISTRICT_REFERENCE_RESOURCE}.provenance.json")
        .read_text()
    )
    assert tool.SOURCE_SHA256 == {
        name: source["sha256"] for name, source in provenance["sources"].items()
    }
    for name in tool.SOURCES.values():
        (tmp_path / name).write_bytes(b"GEO_ID\n")
    out = tmp_path / "table.csv"
    with pytest.raises(SystemExit, match="isn't the file"):
        tool.main(["--source-dir", str(tmp_path), "--out", str(out)])
    assert not out.exists()


class _ReversedEngine(FakeMicrosimulation):
    """The shared fake engine, with persons and households in reverse order."""

    reverse_households = True
    computes_aggregate = False

    def calculate(self, name, period, map_to=None):
        if map_to != "person":
            return super().calculate(name, period, map_to=map_to)
        person = self.dataset.tables["person"].iloc[::-1]
        if name == "in_poverty" and self.computes_aggregate:
            self._known.setdefault("household_income_decile", set()).add(str(period))
        return person[{"in_poverty": "_poor"}.get(name, name)].to_numpy()


def _tables() -> dict[str, pd.DataFrame]:
    tables = population_tables([1, 4, 2, 3, 1], seed=4, person_order=range(10, -1, -1))
    tables["household"] = tables["household"].assign(
        congressional_district_geoid=[101, 101, 102, 5000, 101],
        household_spine=["acs_2024_1yr"] * 3 + ["asec_puf"] * 2,
        TYPEHUGQ=[1.0, 1.0, 3.0, np.nan, np.nan],
        HRHTYPE=[np.nan, np.nan, np.nan, 1.0, 9.0],
    )
    poor = np.asarray([1, 0, 1, 1, 0, np.nan, 0, 1, 0, 0, 1], dtype=np.float64)
    tables["person"] = tables["person"].assign(_poor=poor)
    return tables


@pytest.mark.parametrize("batch_households", [2, 5])
def test_the_tool_matches_the_engines_rows_by_id(batch_households) -> None:
    tool = load_tool("report_us_district_income_poverty")
    tables = _tables()
    rows = tool.household_rows(
        tables,
        2024,
        engine_factory=lambda: (_ReversedEngine, FakeDataset, None),
        batch_households=batch_households,
        log=lambda message: None,
    )
    expected = expected_household_values(tables, 2024)
    assert rows["market_income"].tolist() == (
        expected["household_market_income"].tolist()
    )
    assert rows["group_quarters"].tolist() == [False, False, True, False, True]
    assert rows["source"].tolist() == tables["household"]["household_spine"].tolist()
    person = tables["person"]
    for position, household_id in enumerate(tables["household"]["household_id"]):
        members = person[person["person_household_id"] == household_id]
        # The ACS's group quarters are outside the SPM universe, the ASEC's not.
        inside = tables["household"]["TYPEHUGQ"].iloc[position] != 3
        known = members[members["_poor"].notna() & inside]
        children = known[known["age"] < 18]
        assert rows.loc[position, "people"] == len(known)
        assert rows.loc[position, "poor_people"] == known["_poor"].sum()
        assert rows.loc[position, "children"] == len(children)
        assert rows.loc[position, "poor_children"] == children["_poor"].sum()


def test_the_report_says_which_group_quarters_a_file_cannot_tell() -> None:
    """December's state and district file has the ACS's column and no HRHTYPE."""
    tool = load_tool("report_us_district_income_poverty")
    household = _tables()["household"].drop(columns="HRHTYPE")
    assert tool.group_quarters_columns(household) == {
        "TYPEHUGQ": "read",
        "HRHTYPE": "not in the file: ASEC group quarters count as households",
    }


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"TYPEHUGQ": None}, "^3 ACS household"),
        ({"TYPEHUGQ": [1.0, np.nan, 3.0, np.nan, np.nan]}, "^1 ACS household"),
        ({"TYPEHUGQ": [1.0, 0.0, 3.0, np.nan, np.nan]}, "^1 ACS household"),
        ({"TYPEHUGQ": [True, 2, 3, None, None]}, "^3 ACS household"),
        ({"TYPEHUGQ": [1.0, 1.0, 3.0, 2.0, np.nan]}, "^1 household.* another survey"),
        ({"household_spine": None}, "^2 household.* without household_spine"),
        ({"household_spine": None, "TYPEHUGQ": None}, "^5 household"),
        ({"household_spine": ["acs_2030"] + ["asec_puf"] * 4}, "names no known survey"),
    ],
)
def test_the_tool_refuses_acs_rows_that_may_be_group_quarters(changes, message) -> None:
    tool = load_tool("report_us_district_income_poverty")
    tables = _tables()
    household = tables["household"]
    for column, values in changes.items():
        if values is None:
            household = household.drop(columns=column)
        else:
            household = household.assign(**{column: values})
    tables["household"] = household
    with pytest.raises(ValueError, match=message):
        tool.household_rows(tables, 2024, engine_factory=lambda: (None, None, None))


def test_a_file_without_acs_rows_needs_no_acs_column() -> None:
    tool = load_tool("report_us_district_income_poverty")
    tables = _tables()
    tables["household"] = (
        tables["household"].drop(columns="TYPEHUGQ").assign(household_spine="asec_puf")
    )
    rows = tool.household_rows(
        tables,
        2024,
        engine_factory=lambda: (_ReversedEngine, FakeDataset, None),
        log=lambda message: None,
    )
    assert rows["group_quarters"].tolist() == [False] * 4 + [True]
    assert tool.group_quarters_columns(tables["household"]) == {
        "TYPEHUGQ": "not in the file: it has no ACS record",
        "HRHTYPE": "read",
    }


def test_the_tool_refuses_a_batch_that_sums_over_the_population() -> None:
    tool = load_tool("report_us_district_income_poverty")
    engine = type("Aggregating", (_ReversedEngine,), {"computes_aggregate": True})
    arguments = {
        "engine_factory": lambda: (engine, FakeDataset, None),
        "log": lambda message: None,
    }
    with pytest.raises(ValueError, match="household_income_decile"):
        tool.household_rows(_tables(), 2024, batch_households=2, **arguments)
    assert len(tool.household_rows(_tables(), 2024, **arguments)) == 5


def test_the_tool_refuses_a_file_without_districts() -> None:
    tool = load_tool("report_us_district_income_poverty")
    tables = _tables()
    tables["household"] = tables["household"].drop(
        columns="congressional_district_geoid"
    )
    with pytest.raises(ValueError, match="congressional_district_geoid"):
        tool.household_rows(tables, 2024, engine_factory=lambda: (None, None, None))


def test_the_tool_writes_a_report_that_names_its_dataset(tmp_path, capsys) -> None:
    pytest.importorskip("tables")
    tool = load_tool("report_us_district_income_poverty")
    dataset = write_population_h5(_tables(), tmp_path / "us.h5", year=2024)
    out = tmp_path / "report.json"
    plan = ["--district-plan", "119th_congress"]
    assert not tool.main(
        [str(dataset), "--out", str(out), *plan],
        engine_factory=lambda: (_ReversedEngine, FakeDataset, None),
    )
    report = json.loads(out.read_text())
    assert report["produced_from"]["district_plan"] == {
        "plan": "119th_congress",
        "named_by": "the caller",
    }
    assert set(report["produced_from"]["group_quarters"].values()) == {"read"}
    assert report["period"] == 2024
    assert report["produced_from"]["dataset"] == "us.h5"
    assert report["produced_from"]["dataset_sha256"] == (
        hashlib.sha256(dataset.read_bytes()).hexdigest()
    )
    assert report["all"]["districts_with_records"] == 3
    # The only record of 0102 is a group-quarters one.
    assert "0102" in report["all"]["districts_without_households"]
    assert report["all"]["by_district"]["0102"]["households"] == 0
    assert set(report["by_source"]) == {"acs_2024_1yr", "asec_puf"}
    assert "poverty_rate" in capsys.readouterr().out


def test_a_file_of_another_district_plan_is_refused(tmp_path) -> None:
    """Both plans have a district 0101, so only the file's word can tell."""
    pytest.importorskip("tables")
    tool = load_tool("report_us_district_income_poverty")
    dataset = write_population_h5(_tables(), tmp_path / "us.h5", year=2024)
    current = "119th_congress"
    with pytest.raises(SystemExit, match="doesn't say which Congress"):
        tool.district_plan(dataset, None)
    with pytest.raises(SystemExit, match="118th_congress"):
        tool.district_plan(dataset, "118th_congress")

    def write(plan) -> None:
        with pd.HDFStore(dataset, mode="a") as store:
            store.get_node("/")._v_attrs[CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR] = (
                plan
            )

    write(current)
    for stated in (None, current):
        assert tool.district_plan(dataset, stated) == {
            "plan": current,
            "named_by": "the file",
        }
    with pytest.raises(SystemExit, match="not 118th_congress"):
        tool.district_plan(dataset, "118th_congress")
    write("118th_congress")
    for stated in (None, current):
        with pytest.raises(SystemExit, match="118th_congress"):
            tool.main([str(dataset), *(["--district-plan", stated] if stated else [])])


@pytest.mark.parametrize(
    "ladder",
    [
        "populace_block_ladder_vintages",
        "populace_geography_ladder_vintages",
        "populace_puma_ladder_vintages",
    ],
)
def test_a_ladder_names_the_district_plan_too(tmp_path, ladder) -> None:
    pytest.importorskip("tables")
    tool = load_tool("report_us_district_income_poverty")
    current, other = "119th_congress", "118th_congress"
    target = CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR
    layers = {
        plan: json.dumps({"block": "2020", "congressional_district": plan})
        for plan in (current, other)
    }

    def dataset(**attributes) -> Path:
        path = write_population_h5(_tables(), tmp_path / "us.h5", year=2024)
        with pd.HDFStore(path, mode="a") as store:
            for name, value in attributes.items():
                store.get_node("/")._v_attrs[name] = value
        return path

    named = {"plan": current, "named_by": "the file"}
    assert tool.district_plan(dataset(**{ladder: layers[current]}), None) == named
    both = {ladder: layers[current], target: current}
    assert tool.district_plan(dataset(**both), current) == named
    for stated in (None, current):
        with pytest.raises(SystemExit, match="has districts of 118th_congress"):
            tool.district_plan(dataset(**{ladder: layers[other]}), stated)
        contradictory = {ladder: layers[other], target: current}
        with pytest.raises(SystemExit, match="more than one district plan"):
            tool.district_plan(dataset(**contradictory), stated)
    # A damaged ladder isn't one that says nothing.
    district = '"congressional_district"'
    for text, why in (
        (f'{{{district}: "{other}", {district}: "{current}"}}', "named twice"),
        (f"{{{district}: null}}", "congressional_district names no vintage"),
        (f'{{{district}: ""}}', "congressional_district names no vintage"),
        (f'{{{district}: "{current} "}}', "congressional_district names no vintage"),
        # The word is there, so the caller's plan must not stand in for it.
        (f'{{"congressional_district ": "{other}"}}', "no ladder has a layer"),
        (f'{{{district}: "{current}", "blocks": "2020"}}', "no ladder has a layer"),
        ('{"block": []}', "block names no vintage"),
        ('{"block": NaN}', "NaN is no JSON"),
        (f'{{{district}: "{current}", "block": Infinity}}', "Infinity is no JSON"),
        ("[]", "no list of layers"),
        ("", "is damaged"),
    ):
        with pytest.raises(SystemExit, match=why):
            tool.district_plan(dataset(**{ladder: text}), current)
    # A ladder without district layer says nothing about districts, and
    # neither does the empty record of a builder that knew no vintages.
    for text in (json.dumps({"block": "2020"}), "{}"):
        silent = dataset(**{ladder: text})
        with pytest.raises(SystemExit, match="doesn't say which Congress"):
            tool.district_plan(silent, None)
        assert tool.district_plan(silent, current) == {
            "plan": current,
            "named_by": "the caller",
        }


@pytest.mark.parametrize("puma_vintages_known", [True, False])
def test_the_records_that_the_builders_write_are_read(
    tmp_path, puma_vintages_known
) -> None:
    """Every layer name comes from the ladders and the staging tool themselves."""
    pytest.importorskip("tables")
    from microcosm.build.us_runtime.block_location import UsLocationLadder
    from microcosm.build.us_runtime.geography_ladder import (
        GEOGRAPHY_LADDER_VINTAGES_ATTR,
        US_BLOCK_LADDER_DERIVED_LAYERS,
        UsBlockLadder,
    )
    from microcosm.build.us_runtime.puma_ladder import (
        US_PUMA_LADDER_DERIVED_LAYERS,
        UsPumaLadder,
    )

    tool = load_tool("report_us_district_income_poverty")
    staging = load_tool("build_us_acs_multispine_base")._legacy
    current = "119th_congress"

    def metadata(layers, anchor) -> dict:
        vintages = {
            layer: {"vintage": current if layer == "congressional_district" else "2020"}
            for layer in layers
        }
        return {"layers": vintages, f"{anchor}_vintage": "2020"}

    blocks = SimpleNamespace(
        metadata=metadata((*US_BLOCK_LADDER_DERIVED_LAYERS, "puma"), "block")
    )
    blocks.layer_vintages = UsBlockLadder.layer_vintages.fget(blocks)
    block = UsLocationLadder.layer_vintages.fget(
        SimpleNamespace(blocks=blocks, puma=object())
    )
    puma = UsPumaLadder.layer_vintages.fget(
        SimpleNamespace(metadata=metadata(US_PUMA_LADDER_DERIVED_LAYERS, "puma"))
    )
    assert {"block", "puma", "congressional_district"} <= set(block)
    attributes = staging.location_root_attributes(
        location_rule="block_v1",
        location_seed=0,
        location_clones=1,
        block_ladder_sha256="a" * 64,
        block_ladder_vintages=block,
        puma_ladder_sha256="b" * 64,
        puma_ladder_vintages=puma if puma_vintages_known else {},
    )
    attributes[GEOGRAPHY_LADDER_VINTAGES_ATTR] = json.dumps(block, sort_keys=True)
    path = write_population_h5(_tables(), tmp_path / "us.h5", year=2024)
    with pd.HDFStore(path, mode="a") as store:
        for name, value in attributes.items():
            store.get_node("/")._v_attrs[name] = value
    assert tool.district_plan(path, None) == {"plan": current, "named_by": "the file"}
