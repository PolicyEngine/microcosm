"""The two reports on Belgium's pension step, on small tables worked out by hand.

Every person, weight and rate here is made up. The published figures are the ones that
the marks compare with. No US record and no build of Belgium has been measured.
"""

from __future__ import annotations

import json
from itertools import product

import numpy as np
import pandas as pd
import pytest

from tools import check_be_pension_counts as check
from tools import report_be_pensions as report
from tools.generate_be_target_references import (
    PENSION_AGES,
    PENSION_AIMS,
    PENSION_COUNTS,
    pension_band_weights,
    pension_residents_name,
    pension_row_pairs,
    pensioners_name,
)

HIDDEN = "withheld"
REGIONS, SEXES = ("BE1", "BE2", "BE3"), ("female", "male")
BANDS = {"60_64": 60, "65_69": 65, "70_74": 70, "75_79": 75, "80_84": 80, "85_plus": 85}


def _rates(value, *, old=False):
    """Split each regional total into distinct rows without changing its sum."""
    rates = {}
    for region, sex, band in product(REGIONS, SEXES, BANDS):
        groups = {"": 1}
        if sex == "female" and not old:
            groups = (
                {"__widowed": 0.25, "__all_others": 0.75}
                if band == "60_64"
                else {
                    "__married": 0.5,
                    "__never_married": 0.125,
                    "__widowed_or_divorced": 0.375,
                }
            )
        pensioners, residents = value(region, sex, band)
        for suffix, fraction in groups.items():
            cell = f"{region.lower()}__{sex}__{band}{suffix}"
            rates[f"pensionstat_legal_pensioners__{cell}"] = pensioners * fraction
            rates[f"statbel_residents_by_region_sex_pension_age__{cell}"] = (
                residents * fraction
            )
    return rates


@pytest.fixture
def small_is_under_10(monkeypatch):
    """The same rule with a lower limit, so the tables stay short."""
    monkeypatch.setattr(check, "SMALLEST_GROUP", 10)


def _verdicts(item):
    """Every verdict in a report, in order."""
    if isinstance(item, dict):
        for key, value in item.items():
            if key == "verdict":
                yield value
            yield from _verdicts(value)
    elif isinstance(item, list):
        for value in item:
            yield from _verdicts(value)


def _leaves(item, path=()):
    if isinstance(item, dict | list):
        pairs = item.items() if isinstance(item, dict) else enumerate(item)
        for key, value in pairs:
            yield from _leaves(value, (*path, key))
    else:
        yield path, item


def _by_name(lines):
    return {line["name"]: line for line in lines}


def _missed(found, name):
    return [
        line["name"]
        for line in found["marks"][name]["lines"]
        if line["verdict"] == "failed"
    ]


# ---------------------------------------------------------------------------
# Withholding
# ---------------------------------------------------------------------------


def _shown(sizes, *groups, behind="people"):
    """Which figures are shown. A group is a tuple of the parts it holds."""
    part = np.repeat(np.arange(len(sizes)), sizes)
    lines = [{"value": 1} for _ in groups]
    check.withhold(
        [
            (line, ["value"], {behind: [np.isin(part, group)]})
            for line, group in zip(lines, groups, strict=True)
        ],
        len(part),
    )
    return [line["value"] != HIDDEN for line in lines]


@pytest.mark.parametrize(
    ("size", "shown"), [(0, True), (1, False), (999, False), (1_000, True)]
)
def test_a_group_of_1_to_999_rows_is_withheld(size, shown):
    assert _shown([size, 5_000], [0]) == [shown]


def test_the_limit_is_the_job_reports():
    assert check.SMALLEST_GROUP == 1_000


@pytest.mark.parametrize(
    ("sizes", "groups", "shown"),
    [
        # A total and all but one of its parts.
        ((20, 15, 9), [(0, 1, 2), (0,), (1,), (2,)], [1, 1, 0, 0]),
        ((20, 15, 10), [(0, 1, 2), (0,), (1,), (2,)], [1, 1, 1, 1]),
        # Two totals that differ by a few people.
        ((20, 9), [(0, 1), (0,)], [1, 0]),
        # Two groups that overlap: their difference rests on 4 + 5 people.
        ((20, 4, 5), [(0, 1), (0, 2)], [1, 0]),
        ((20, 5, 5), [(0, 1), (0, 2)], [1, 1]),
        # Three totals: the first less the second, plus the third, less the fourth.
        (
            (20, 20, 20, 9),
            [(0, 1, 3), (0, 2), (1, 2), (0, 1), (2, 3)],
            [1, 1, 1, 0, 0],
        ),
    ],
)
@pytest.mark.usefixtures("small_is_under_10")
def test_sums_and_differences_cannot_give_a_small_group(sizes, groups, shown):
    assert _shown(sizes, *groups) == [bool(one) for one in shown]


@pytest.mark.usefixtures("small_is_under_10")
def test_only_figures_of_one_measure_can_be_subtracted():
    part = np.repeat([0, 1], [20, 9])
    lines = [{"value": 1}, {"value": 1}]
    groups = [part < 2, part == 0]
    check.withhold(
        [
            (line, ["value"], {measure: [group]})
            for line, measure, group in zip(
                lines, ("people", "euros"), groups, strict=True
            )
        ],
        len(part),
    )
    assert [line["value"] for line in lines] == [1, 1]


@pytest.mark.usefixtures("small_is_under_10")
def test_no_small_group_can_be_solved_for_in_random_figures():
    """Solve, person by person, for each secret from everything that is shown."""
    random = np.random.default_rng(3)
    hidden = 0
    for _ in range(60):
        part = np.repeat(np.arange(7), random.integers(1, 25, 7))
        groups = [
            np.isin(part, np.flatnonzero(random.random(7) < 0.5)) for _ in "x" * 9
        ]
        lines = [{"value": 1} for _ in groups]
        check.withhold(
            [
                (line, ["value"], {"people": [group]})
                for line, group in zip(lines, groups, strict=True)
            ],
            len(part),
        )
        shown = [g for g, line in zip(groups, lines, strict=True) if line["value"] == 1]
        hidden += len(groups) - len(shown)
        if not shown:
            continue
        known = np.array(shown, dtype=float).T
        secrets = [group for group in groups if 0 < group.sum() < 10]
        signature = np.array(groups)[:, np.r_[0, np.cumsum(np.bincount(part))[:-1]]]
        for column in np.unique(signature, axis=1).T:
            atom = (np.array(groups).T == column).all(axis=1)
            secrets += [atom] if atom.sum() < 10 and column.any() else []
        for secret in secrets:
            wanted = secret.astype(float)
            found = np.linalg.lstsq(known, wanted, rcond=None)[0]
            assert np.abs(known @ found - wanted).max() > 1e-6
        # No sum of the shown figures may be zero for all but a few people, whichever
        # few they are. Seven parts are few enough to try every choice.
        parts = known[np.r_[0, np.cumsum(np.bincount(part))[:-1]]]
        sizes = np.bincount(part)
        rank = np.linalg.matrix_rank(parts)
        for few in product((False, True), repeat=7):
            few = np.array(few)
            if 0 < sizes[few].sum() < 10:
                assert np.linalg.matrix_rank(parts[~few]) == rank
    assert 0 < hidden < 540


@pytest.mark.parametrize(
    "groups", [(300, 200), (400, 200), (450, 450), (998, 1), (500, 499)]
)
def test_two_small_groups_together_are_withheld(groups):
    """At the real limit: a cell's total less all but two small classes.

    The parts are people of class 11 and 12, barred with a record, class 14, and
    barred without a record. The last two are small, and so is their sum.
    """
    sizes = (3_000, 3_000, 2_000, *groups)
    total, records = (0, 1, 2, 3, 4), (0,)
    shown = _shown(sizes, total, records, (1,), (2,), (3,), (4,))
    assert shown == [True, True, True, False, False, False]


def test_two_small_groups_of_1000_people_together_may_be_worked_out():
    assert _shown((3_000, 500, 500), (0, 1, 2), (0,), (1,), (2,)) == [1, 1, 0, 0]


@pytest.mark.usefixtures("small_is_under_10")
def test_adding_a_figure_twice_gives_no_small_group():
    """Twice the first part and the second, less both other figures: parts 3 and 4."""
    sizes = (20, 20, 20, 4, 5)
    shown = _shown(sizes, (0, 1, 3), (0, 2, 4), (1, 2), (0,))
    assert shown == [True, True, True, False]


@pytest.mark.usefixtures("small_is_under_10")
def test_too_many_choices_to_try_means_withheld(monkeypatch):
    sizes = [5] * 3
    groups = [(0, 1), (1, 2)]
    assert all(_shown(sizes, *groups))
    monkeypatch.setattr(check, "MOST_CHOICES", 0)
    assert not all(_shown(sizes, *groups))


@pytest.mark.usefixtures("small_is_under_10")
def test_the_two_public_files_together_give_no_small_group():
    """Each cell has 45 people with a record and 30 without. Three of those are filled.

    The report's share with a pension, less the check's share with a record, times the
    cell, is the weight of the three. The report shows its part, so the check may not.
    """
    record, filled, neither = (
        {"reason": 1, "record": "retirement", "pension": True},
        {"pension": True},
        {},
    )
    people = [
        {"sex": sex, "age": age, "region": "BE2", **who}
        for sex, age in product(SEXES, BANDS.values())
        for who, size in ((record, 45), (filled, 3), (neither, 27))
        for _ in range(size)
    ]
    line = _by_name(_report(people, internal=False)["marks"]["J"]["lines"])[
        "female__85_plus"
    ]
    assert line["at_starting_weights"] == pytest.approx(64)
    first = {}
    for internal in (True, False):
        found = _count(people, internal=internal)
        (cell,) = (row for row in found["cells"] if row["cell"] == "female__85_plus")
        first[internal] = cell["classes"][0]
    percent = first[True]["percent_at_starting_weights"]
    whole = first[True]["people_at_starting_weights"] / percent * 100
    assert (64 - percent) / 100 * whole == pytest.approx(3)
    for name in ("people", "percent"):
        assert first[False][f"{name}_at_starting_weights"] == HIDDEN


# ---------------------------------------------------------------------------
# Before a build: classes and records
# ---------------------------------------------------------------------------


def test_the_bands_are_the_generators():
    assert [band for band, *_ in PENSION_AGES] == list(BANDS)
    assert [(name, first) for name, first, _ in check.BANDS] == list(BANDS.items())


@pytest.mark.parametrize(
    ("age", "record", "status", "job", "code"),
    [
        (59, "retirement", "retired", False, 0),
        (59, "dependent", "disabled", True, 0),
        (60, "retirement", "retired", False, 11),
        (60, "survivor", "employed", False, 13),
        (60, "no_reason", "retired", False, 99),
        (61, "no_reason", "retired", False, 99),
        (62, "no_reason", "retired", False, 11),
        (62, "none", "retired", False, 12),
        (64, "none", "employed", False, 14),
        (64, "retirement", "employed", True, 15),
        (64, "none", "retired", True, 16),
        (64, "none", "disabled", False, 99),
        (64, "retirement", "disabled", True, 99),
        (64, "dependent", "employed", True, 99),
        (65, "survivor", "disabled", True, 1),
        (65, "no_reason", "employed", False, 1),
        (65, "none", "employed", True, 2),
        (65, "dependent", "disabled", False, 3),
    ],
)
def test_the_classes_are_the_briefs(age, record, status, job, code):
    found = check.pension_class(
        np.array([float(age)]),
        np.array([record], dtype=object),
        np.array([status], dtype=object),
        np.array([job]),
    )
    assert found.tolist() == [code]


@pytest.mark.parametrize(
    ("first", "second", "dollars", "record", "uncovered"),
    [
        (1, 0, 5, "retirement", False),
        (2, 1, 5, "retirement", False),
        (3, 1, 5, "retirement", False),
        (3, 0, 5, "survivor", False),
        (4, 5, 5, "survivor", False),
        (4, 0, 5, "dependent", False),
        (8, 6, 5, "dependent", False),
        (0, 7, 5, "dependent", False),
        (2, 8, 5, "no_reason", False),
        (0, 0, 5, "no_reason", False),
        (2, 0, 5, "none", False),
        (0, 0, 0, "none", False),
        (1, 0, 0, None, True),
        (0, 2, 0, None, True),
        (8, 0, 0, None, True),
    ],
)
def test_the_first_reason_that_applies_wins(first, second, dollars, record, uncovered):
    person = pd.DataFrame(
        {"RESNSS1": [first], "RESNSS2": [second], "SS_VAL": [float(dollars)]}
    )
    records, without = check.us_records(person)
    assert without.tolist() == [uncovered]
    if not uncovered:
        assert records.tolist() == [record]


# ---------------------------------------------------------------------------
# Before a build: the marks
# ---------------------------------------------------------------------------

#: Women: 40% of 1.2 units. Men: 60% of 0.8 units. Together 0.96 units in 18 pairs.
UNIT = 2_405_321 / (0.96 * 18)


def _us_rates(women=0.4, men=0.6):
    share = {"female": women, "male": men}
    size = {"female": 1.2 * UNIT, "male": 0.8 * UNIT}
    return _rates(lambda _, sex, __: (share[sex] * size[sex], size[sex]))


def _us(people):
    """Raw tables. Each person lives alone, unless ``copy_of`` names an earlier one."""
    ids = list(range(1, len(people) + 1))
    first = [
        person.get("copy_of", id_) for id_, person in zip(ids, people, strict=True)
    ]
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": ids,
            "age": [float(person["age"]) for person in people],
            "is_female": [person.get("sex", "male") == "female" for person in people],
            "RESNSS1": [person.get("reason", 0) for person in people],
            "RESNSS2": [person.get("second", 0) for person in people],
            "SS_VAL": [
                float(person.get("dollars", 9 if person.get("reason") else 0))
                for person in people
            ],
            "PEMLR": [person.get("labour", 5) for person in people],
            "source_year": [2024] * len(people),
            "source_household_id": first,
            "source_person_id": first,
        }
    )
    household = pd.DataFrame(
        {
            "household_id": ids,
            "household_weight": [float(person.get("weight", 1)) for person in people],
        }
    )
    return person, household


def _us_cells(share, rows=1):
    """In each of the 12 cells, people with a record and people without."""
    people = []
    for at, (sex, age) in enumerate(product(SEXES, BANDS.values())):
        with_record = share(sex, age)
        shared = {"sex": sex, "age": age}
        people += [
            {**shared, "reason": 1, "weight": (at + 7) * with_record / rows},
            {**shared, "weight": (at + 7) * (1 - with_record) / rows},
        ] * rows
    return people


SOURCE = {"version": "made up", "date": "2026-12-25"}


def _count(people, change=None, **more):
    person, household = _us(people)
    if change:
        change(person)
    given = {"rates": _us_rates(), "source": SOURCE, "internal": True} | more
    return check.pension_counts(person, household, **given)


@pytest.mark.parametrize("few", [(300, 200), (400, 200), (450, 450)])
def test_a_cells_people_and_percents_give_no_two_small_classes(few):
    """People over percent gives a cell's total. All but two small classes are shown."""
    status = {"employed": 1, "disabled": 6}
    people = [
        {"sex": "female", "age": 62, **who}
        for who, size in (
            ({"reason": 1}, 3_000),
            ({}, 3_000),
            ({"reason": 1, "PEMLR": status["disabled"]}, 2_000),
            ({"PEMLR": status["employed"]}, few[0]),
            ({"PEMLR": status["disabled"]}, few[1]),
        )
        for _ in range(size)
    ]

    def employ(person):
        person["PEMLR"] = [who.get("PEMLR", 5) for who in people]

    found = _count(people, employ, internal=False)
    (cell,) = (row for row in found["cells"] if row["cell"] == "female__60_64")
    shown = {row["class"]: row["people_at_us_weights"] for row in cell["classes"]}
    assert shown["14"] == HIDDEN
    # The cell's total, less these three, would be the two small classes.
    three = [shown["11"], shown["12"], shown["of_99"]]
    assert HIDDEN in three
    full = _count(people, employ, internal=True)
    (whole,) = (row for row in full["cells"] if row["cell"] == "female__60_64")
    sizes = {row["class"]: row["people_at_us_weights"] for row in whole["classes"]}
    assert min(sizes[name] for name in ("11", "12", "of_99", "14")) > 0


def test_the_public_check_shares_no_weights_with_the_report():
    """The report has the same people at starting weights, and could complete a sum."""
    people = [
        {"sex": sex, "age": age, "reason": reason}
        for sex, age in product(SEXES, BANDS.values())
        for reason in (0, 1)
        for _ in range(1_000)
    ]
    public, full = (_count(people, internal=internal) for internal in (False, True))
    for found, hidden in ((public, True), (full, False)):
        rows = [row for cell in found["cells"] for row in cell["classes"]]
        starting = {
            key: [row[key] for row in rows]
            for key in ("people_at_starting_weights", "percent_at_starting_weights")
        }
        for values in starting.values():
            assert len(values) == 10 * 3 + 2 * 8
            assert all((value == HIDDEN) is hidden for value in values)
        assert (check.TWO_FILES in found["notes"]) is hidden
        # The marks' own weights stay.
        assert rows[0]["percent_at_us_weights"] == 50


def _failed(found):
    return [
        name for name, mark in found["marks"].items() if mark["verdict"] == "failed"
    ]


@pytest.mark.parametrize(
    ("scale", "failed", "sexes", "cells"),
    [
        (1.0, "", [], 0),
        (1.049, "", [], 0),
        (1.051, "A", [], 0),
        (0.951, "", [], 0),
        (0.949, "A", [], 0),
        # Men: 0.6 times 8.3% is 5 points.
        (0.918, "A", [], 0),
        (0.915, "AB", ["male"], 0),
        (0.874, "AB", ["female", "male"], 0),
        # Men: 0.6 times 16.7% is 10 points.
        (0.834, "AB", ["female", "male"], 0),
        (0.832, "ABC", ["female", "male"], 6),
        (0.749, "ABC", ["female", "male"], 12),
        (0.701, "ABC", ["female", "male"], 12),
        (0.699, "ABCD", ["female", "male"], 12),
    ],
)
def test_marks_a_to_d_each_at_their_own_limit(scale, failed, sexes, cells):
    usual = {"female": 0.4, "male": 0.6}
    found = _count(_us_cells(lambda sex, _: usual[sex] * scale))
    assert "".join(_failed(found)) == failed
    assert _missed(found, "B") == sexes
    assert len(_missed(found, "C")) == cells
    line, beside = found["marks"]["A"]["lines"]
    assert line["model"] == pytest.approx(2_405_321 * scale)
    assert line["published"] == 2_405_321
    assert line["distance"] == pytest.approx(100 * abs(scale - 1), abs=1e-6)
    assert (beside["published"], beside["verdict"]) == (2_222_763, None)
    for sex in found["marks"]["D"]["lines"]:
        assert sex["model"] == pytest.approx(100 * scale)
    women, men = found["marks"]["B"]["lines"]
    assert (women["published"], men["published"]) == (
        pytest.approx(40),
        pytest.approx(60),
    )
    assert women["model"] == pytest.approx(40 * scale)
    assert found["marks"]["E"]["verdict"] == "passed"


def test_one_sex_or_one_band_can_miss_alone():
    usual = {"female": 0.4, "male": 0.6}

    def women_65(low):
        return _count(
            _us_cells(
                lambda sex, age: low if (sex, age) == ("female", 65) else usual[sex]
            )
        )

    # 11 points in one band of six is 1.8 points for women.
    found = women_65(0.29)
    assert _failed(found) == ["C"]
    assert _missed(found, "C") == ["female__65_69"]
    # The first band isn't in mark D.
    found = _count(_us_cells(lambda sex, age: 0 if age == 60 else usual[sex]))
    assert [line["model"] for line in found["marks"]["D"]["lines"]] == [
        pytest.approx(100),
        pytest.approx(100),
    ]
    found = _count(_us_cells(lambda sex, _: usual[sex] * (0.6 if sex == "male" else 1)))
    assert _missed(found, "D") == ["male"]
    swapped = {"female": 0.6, "male": 0.4}
    assert _missed(_count(_us_cells(lambda sex, _: swapped[sex])), "B") == [
        "female",
        "male",
    ]


def test_every_count_mark_reads_us_weights():
    """Each cell has one household with a record and one without: 50% if all are alike."""
    half = _us_rates(0.5, 0.5)
    found = _count(_us_cells(lambda *_: 0.3), rates=half)
    assert _failed(found) == ["A", "B", "C", "D"]
    found = _count(_us_cells(lambda *_: 0.5), rates=_us_rates(0.3, 0.3))
    assert "B" in _failed(found) and "C" in _failed(found)
    row = found["cells"][0]["classes"][0]
    assert row["percent_at_us_weights"] == row["percent_at_starting_weights"] == 50
    # Weights 0.3 to 0.7, and one household each.
    row = _count(_us_cells(lambda *_: 0.3), rates=half)["cells"][0]["classes"][0]
    assert row["percent_at_us_weights"] == pytest.approx(30)
    assert row["percent_at_starting_weights"] == pytest.approx(50)


def test_starting_weights_count_a_surveyed_household_once():
    people = [
        {"age": 70, "reason": 1, "weight": 6},
        {"age": 70, "reason": 1, "weight": 2, "copy_of": 1},
        {"age": 70, "weight": 4},
    ]
    found = _count(people)
    cell = next(row for row in found["cells"] if row["cell"] == "male__70_74")
    first, second, third = cell["classes"]
    assert [row["class"] for row in cell["classes"]] == ["1", "2", "3"]
    assert first["people_at_us_weights"] == 8
    # Two copies share one household's weight. Both sets add up to 12 people.
    assert first["people_at_starting_weights"] == pytest.approx(6)
    assert second["people_at_starting_weights"] == pytest.approx(6)
    assert third["people_at_us_weights"] == 0
    # The other 11 cells hold nobody, so A and B can't be measured.
    assert found["marks"]["A"]["verdict"] == found["marks"]["C"]["verdict"]
    assert found["marks"]["A"]["verdict"] in ("not measured", "failed")
    assert found["marks"]["B"]["lines"][0]["model"] == "not measured"


def test_class_sizes_at_60_to_64_and_the_barred():
    shared = {"age": 61, "sex": "female"}
    people = [
        {**shared, "weight": 1, "reason": 1},
        {**shared, "weight": 2},
        {**shared, "weight": 4, "reason": 3, "labour": 2},
        {**shared, "weight": 8, "labour": 1},
        {**shared, "weight": 16, "labour": 6},
        {**shared, "weight": 32, "labour": 6, "reason": 1},
        {**shared, "weight": 64, "reason": 8},
        {**shared, "weight": 128, "reason": 4},
        {"age": 59, "weight": 999, "reason": 1},
    ]
    found = _count(people)
    cell = found["cells"][0]
    assert cell["cell"] == "female__60_64"
    assert {row["class"]: row["people_at_us_weights"] for row in cell["classes"]} == {
        "11": 1,
        "12": 2,
        "13": 4,
        "14": 8,
        "15": 0,
        "16": 0,
        "99": 240,
        "of_99": 96,
    }
    line = _by_name(found["marks"]["C"]["lines"])["female__60_64"]
    # Only classes 11 and 13 have a record that counts: 5 of 255.
    assert line["model"] == pytest.approx(100 * 5 / 255)
    assert "codes 11 to 14 are too large" in " ".join(found["notes"])
    assert found["source"] == SOURCE


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("RESNSS1", 3),
        ("RESNSS2", 8),
        ("SS_VAL", 10.0),
        ("PEMLR", 1),
        ("age", 71.0),
        ("is_female", True),
    ],
)
def test_mark_e_stops_at_a_copy_that_differs(column, value):
    people = _us_cells(lambda sex, _: {"female": 0.4, "male": 0.6}[sex])
    people += [{"age": 70, "reason": 1, "weight": 1e-9}]
    people += [{**people[-1], "copy_of": len(people)}]
    assert _count(people)["marks"]["E"]["verdict"] == "passed"

    def change(person):
        person.loc[len(person) - 1, column] = value

    found = _count(people, change)
    assert _failed(found) == ["E"]
    assert found["marks"]["E"]["lines"][0]["model"] == 1
    # The published file says that it failed, and not for how many.
    line = _count(people, change, internal=False)["marks"]["E"]["lines"][0]
    assert (line["model"], line["verdict"]) == (HIDDEN, "failed")


def test_a_reason_without_dollars_leaves_every_mark_unmeasured():
    people = _us_cells(lambda sex, _: {"female": 0.4, "male": 0.6}[sex])
    people += [{"age": 30, "reason": 2, "dollars": 0}] * 3
    found = _count(people)
    assert found["a_reason_and_no_dollars"]["people"] == 3
    assert {mark["verdict"] for mark in found["marks"].values()} == {"not measured"}
    assert found["cells"] == "not measured"
    found = _count(people, internal=False)
    assert found["a_reason_and_no_dollars"]["people"] == HIDDEN


def test_a_missing_raw_column_is_not_measured():
    people = _us_cells(lambda sex, _: {"female": 0.4, "male": 0.6}[sex])
    found = _count(people, lambda person: person.drop(columns="RESNSS2", inplace=True))
    assert {mark["verdict"] for mark in found["marks"].values()} == {"not measured"}
    assert found["missing_columns"] == ["RESNSS2"]
    found = _count(
        people, lambda person: person.drop(columns="source_year", inplace=True)
    )
    assert found["marks"]["A"]["verdict"] == "passed"
    assert found["marks"]["E"]["verdict"] == "not measured"
    row = found["cells"][0]["classes"][0]
    assert row["people_at_starting_weights"] == "not measured"


@pytest.mark.parametrize(("rows", "shown"), [(999, False), (1_000, True)])
def test_the_count_withholds_cells_under_1000_rows(rows, shown):
    """Women of 60 to 64 have ``rows`` people with a record. Weights play no part."""
    people = _us_cells(lambda *_: 0.5, rows=1_000)
    first = [
        person for person in people if person["age"] == 60 and person["sex"] == "female"
    ]
    rest = [person for person in people if person not in first[:2]]
    holders = [person for person in first if "reason" in person][:rows]
    others = [person for person in first if "reason" not in person]
    people = holders + others + rest
    full, found = _count(people), _count(people, internal=False)
    lines = _by_name(found["marks"]["C"]["lines"])
    assert (lines["female__60_64"]["model"] != HIDDEN) == shown
    assert (lines["female__60_64"]["distance"] != HIDDEN) == shown
    row = found["cells"][0]["classes"][0]
    for name in ("people", "percent"):
        assert (row[f"{name}_at_us_weights"] != HIDDEN) == shown
        assert row[f"{name}_at_starting_weights"] == HIDDEN
    # Both totals from 65 are shown. With them, a sex's total or the men of 60 to 64
    # would give the women of 60 to 64 back.
    hidden = {
        (name, line["name"])
        for name, mark in found["marks"].items()
        for line in mark["lines"]
        if line["model"] == HIDDEN
    }
    linked = {("B", "female"), ("B", "male"), ("C", "male__60_64")}
    assert hidden == (set() if shown else {("C", "female__60_64"), *linked})
    assert list(_verdicts(found)) == list(_verdicts(full))
    assert found["notice"].startswith("Figures for 1 to 999 surveyed people")


def _raises(message, change=None, **more):
    person, household = _us(_us_cells(lambda *_: 0.5))
    if change:
        change(person, household)
    given = {"rates": _us_rates(), "source": SOURCE} | more
    with pytest.raises(ValueError, match=message):
        check.pension_counts(person, household, **given)


def test_the_count_refuses():
    _raises("needs a version", source={"version": "x"})
    _raises("needs a version", source={"version": "x", "date": ""})
    _raises("lack", rates={})
    _raises("above zero", rates=_rates(lambda *_: (0, 1)))
    _raises("more pensioners than residents", rates=_rates(lambda *_: (2, 1)))

    def code(name, value):
        def change(person, _):
            person.loc[0, name] = value

        return change

    _raises("RESNSS1 holds an unknown code in some rows", code("RESNSS1", 9))
    _raises("PEMLR holds an unknown code in some rows", code("PEMLR", 8))
    _raises("SS_VAL holds a negative value", code("SS_VAL", -1.0))
    _raises("PEMLR holds a value that isn't finite", code("PEMLR", np.nan))
    _raises(
        "each person's household once",
        lambda person, _: person.update({"person_household_id": [99] * len(person)}),
    )


# ---------------------------------------------------------------------------
# After a build: tables
# ---------------------------------------------------------------------------

RESIDENTS = {"BE1": 1_000, "BE2": 3_000, "BE3": 2_000}
SHARES = {"female": 0.4, "male": 0.6}


def _step_rates():
    """36,000 pensioners: 6,000, 18,000 and 12,000 by region, 14,400 of them women."""
    return _rates(
        lambda region, sex, _: (SHARES[sex] * RESIDENTS[region], RESIDENTS[region])
    )


NUMBERS = {
    "pay": "employment_income",
    "nonfarm": "nonfarm_self_employment_income",
    "farm": "farm_self_employment_income",
}
TAX = {
    "owed": "belgium_self_employed_selected_annual_social_contribution",
    "tax_s": "belgium_pit_self_employment_federal_regional_and_local_tax_before_"
    "withholding",
    "state_s": "belgium_pit_self_employment_reduced_state_tax_after_autonomy_factor",
    "regional_s": "belgium_pit_self_employment_regional_additional_tax",
    "communal": "belgium_pit_self_employment_communal_additional_tax_rate",
    "withheld": "belgium_pit_pensioner_annual_social_withholding",
    "state_p": "belgium_pit_pensioner_reduced_state_tax_after_autonomy_factor",
    "local_p": "belgium_pit_pensioner_local_additional_tax",
    "tax_p": "belgium_pit_pensioner_federal_and_local_tax_before_withholding",
    "credit": "belgium_pit_pensioner_article_153_tax_share_attributable_to_pension_"
    "income",
    "total": "individual_income_tax_total",
}


def _table(people, amounts=True):
    ids = list(range(1, len(people) + 1))

    def column(name, usual, kind=None):
        return [(kind or type(usual))(person.get(name, usual)) for person in people]

    table = pd.DataFrame(
        {
            "person_id": ids,
            "take_up_seed": [
                person.get("seed", id_) for id_, person in zip(ids, people, strict=True)
            ],
            "person_household_id": [
                person.get("home", 1_000_000 + id_)
                for id_, person in zip(ids, people, strict=True)
            ],
            "partner_person_id": pd.array(
                [person.get("partner") for person in people], "Int64"
            ),
            "region_nuts1": column("region", "BE2"),
            "sex": column("sex", "male"),
            "age": column("age", 70),
            "us_pension_record": column("record", "none"),
            "labour_force_status": column("status", "retired"),
            "legal_marital_status": column("marital", "married"),
            "has_belgian_job": column("job", False),
            "receives_legal_pension": column("pension", False),
            **{name: column(short, 0.0) for short, name in NUMBERS.items()},
        }
    )
    table["pension_standin_class"] = check.pension_class(
        table["age"].to_numpy(float),
        table["us_pension_record"].to_numpy(object),
        table["labour_force_status"].to_numpy(object),
        table["has_belgian_job"].to_numpy(bool),
    )
    if amounts:
        monthly = [
            person.get("monthly", 200_000) if person.get("pension") else 0
            for person in people
        ]
        table["legal_pension_gross_monthly_cents"] = monthly
        table["legal_pension_gross_annual_cents"] = [
            person.get("yearly", 12 * cents) if cents else 0
            for person, cents in zip(people, monthly, strict=True)
        ]
        for short, name in TAX.items():
            table[name] = column(short, 0.0)
        table["income_tax_file"] = [
            person.get("file", "P" if person.get("pension") else "S")
            for person in people
        ]
        table["belgium_self_employed_has_reached_pension_age"] = table["age"] >= 65
    return table


def _households(table, sources=None):
    ids = sorted(set(table["person_household_id"]))
    return pd.DataFrame(
        {"household_id": ids, "source_household_id": sources or [str(i) for i in ids]}
    )


def _report(people, *, amounts=True, change=None, **more):
    table = _table(people, amounts)
    if change:
        change(table)
    given = {
        "starting": np.array([float(person.get("starting", 1)) for person in people]),
        "calibrated": np.array(
            [float(person.get("calibrated", 1)) for person in people]
        ),
        "rates": _step_rates(),
        "state": "off",
        "internal": True,
        "household": _households(table),
    } | more
    return report.pensions_report(table, given.pop("household"), **given)


def _country(name="calibrated", scale=lambda *_: 1, widows=0.376):
    """In each cell, the right number of pensioners and of others."""
    people = []
    for region, sex, age in product(REGIONS, SEXES, BANDS.values()):
        size, share = RESIDENTS[region], SHARES[sex] * scale(region, sex, age)
        shared = {"region": region, "sex": sex, "age": age}
        pensioner = {**shared, "pension": True, "record": "retirement"}
        if sex == "female" and age >= 65:
            people += [
                {**pensioner, name: size * share * widows, "marital": "widowed"},
                {**pensioner, name: size * share * (1 - widows)},
            ]
        else:
            people += [{**pensioner, name: size * share}]
        people += [{**shared, name: size * (1 - share)}]
    return people


def _line(found, name, line):
    return _by_name(found["marks"][name]["lines"])[line]


# ---------------------------------------------------------------------------
# After a build: who has a pension
# ---------------------------------------------------------------------------


def test_a_table_that_fits_passes():
    """The 36 totals fit. The synthetic wives have a lower rate than the aim."""
    found = _report(_country())
    assert next(iter(found)) == "notice"
    assert _failed(found) == ["weights"]
    assert {name: mark["verdict"] for name, mark in found["marks"].items()} == {
        **dict.fromkeys(("H", "I", "J", "K"), "passed"),
        "widowed_women": None,
        "weights": "failed",
        "M1": "pass",
        "M2": "miss",
        "M3": "not measured",
        "M5": None,
        "M6": "not measured",
    }
    regions = {line["name"]: line["published"] for line in found["marks"]["I"]["lines"]}
    assert regions == {
        "BE1": pytest.approx(6_000),
        "BE2": pytest.approx(18_000),
        "BE3": pytest.approx(12_000),
    }
    cells = _by_name(found["marks"]["J"]["lines"])
    assert len(cells) == 12
    assert cells["female__85_plus"]["published"] == pytest.approx(40)
    assert cells["male__60_64"]["published"] == pytest.approx(60)
    first = found["us_records_alone"]
    assert first["note"] == (
        "After the fill the count matches because it was made to. That is no evidence "
        "for the rule."
    )
    assert [(line["name"], line["published"]) for line in first["lines"]] == [
        ("from_60", pytest.approx(36_000)),
        ("female", pytest.approx(14_400)),
        ("male", pytest.approx(21_600)),
    ]
    mix = _by_name(found["age_mix"]["lines"])
    assert mix["male__75_79"]["published"] == pytest.approx(100 / 6)
    assert mix["male__75_79"]["distance"] == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize(
    ("place", "scale", "failed", "missed"),
    [
        ("BE1", 1.049, [], []),
        ("BE1", 1.051, ["I"], ["BE1"]),
        ("BE3", 0.951, [], []),
        ("BE3", 0.949, ["I"], ["BE3"]),
        ("BE2", 1.051, ["I"], ["BE2"]),
    ],
)
def test_mark_i_holds_each_region_to_5_percent(place, scale, failed, missed):
    found = _report(_country(scale=lambda region, *_: scale if region == place else 1))
    assert _failed(found) == [*failed, "weights"]
    assert _missed(found, "I") == missed


@pytest.mark.parametrize(
    ("scale", "missed"),
    [(1.079, []), (1.081, ["male__70_74"]), (0.921, []), (0.919, ["male__70_74"])],
)
def test_mark_j_is_8_percent_of_the_rate_not_8_points(scale, missed):
    """At 60%, 8 points would be 13.3% of the rate."""
    found = _report(
        _country(scale=lambda _, sex, age: scale if (sex, age) == ("male", 70) else 1)
    )
    assert _missed(found, "J") == missed
    line = _line(found, "J", "male__70_74")
    assert line["model"] == pytest.approx(60 * scale)
    assert line["distance"] == pytest.approx(100 * abs(scale - 1))


@pytest.mark.parametrize("weight", [0, 1e-9, 5])
def test_mark_h_allows_no_barred_person_at_any_weight(weight):
    people = _country()
    barred = {"age": 63, "status": "disabled", "calibrated": weight}
    found = _report([*people, barred])
    assert found["marks"]["H"]["verdict"] == "passed"
    for wrong in (
        {**barred, "pension": True, "record": "retirement"},
        {**barred, "pension": True, "status": "retired", "record": "dependent"},
        {
            **barred,
            "pension": True,
            "status": "retired",
            "age": 61,
            "record": "no_reason",
        },
    ):
        found = _report([*people, wrong])
        assert found["marks"]["H"]["verdict"] == "failed"


@pytest.mark.parametrize(("with_a_job", "verdict"), [(100, "passed"), (101, "failed")])
def test_mark_k_allows_10_percent_with_a_job(with_a_job, verdict):
    people = [
        {"age": 64, "pension": True, "job": True, "calibrated": with_a_job},
        {"age": 60, "pension": True, "calibrated": 1_000 - with_a_job - 300},
        {"age": 60, "pension": True, "calibrated": 300, "status": "employed"},
        # Neither of these is a pensioner of 60 to 64.
        {"age": 65, "pension": True, "job": True, "calibrated": 9_000},
        {"age": 64, "job": True, "calibrated": 9_000},
    ]
    found = _report(people)
    assert found["marks"]["K"]["verdict"] == verdict
    assert _line(found, "K", "with_a_belgian_job")["model"] == pytest.approx(
        with_a_job / 10
    )
    beside = _line(found, "K", "employed_at_the_us_interview")
    assert (beside["model"], beside["verdict"]) == (pytest.approx(30), None)


@pytest.mark.parametrize("widows", [0.376, 0.427, 0.05])
def test_widowed_women_have_a_distance_and_no_verdict(widows):
    people = _country(widows=widows)
    # Not women pensioners from 65.
    people += [
        {"marital": "widowed", "pension": True, "calibrated": 9_000},
        {"marital": "widowed", "sex": "female", "calibrated": 9_000},
        {"marital": "widowed", "sex": "female", "age": 64, "pension": True}
        | {"calibrated": 9_000},
    ]
    found = _report(people)
    mark = found["marks"]["widowed_women"]
    assert (mark["verdict"], mark["passes_if"], mark["if_it_misses"]) == (None,) * 3
    line = _line(found, "widowed_women", "women")
    assert line["model"] == pytest.approx(100 * widows)
    assert (line["published"], line["limit"], line["verdict"]) == (37.6, None, None)
    assert line["distance"] == pytest.approx(abs(100 * widows - 37.6), abs=1e-9)


@pytest.mark.parametrize(
    ("rule", "limit", "inside", "outside"),
    [
        ("distance", 5, 5 * (1 + 5e-10), 5 * (1 + 2e-9)),
        ("at most", 10, 10 * (1 + 5e-10), 10 * (1 + 2e-9)),
        ("at least", 3_000, 3_000 * (1 - 5e-10), 3_000 * (1 - 2e-9)),
        ("between", [13, 20], 13 * (1 - 5e-10), 13 * (1 - 2e-9)),
        ("between", [13, 20], 20 * (1 + 5e-10), 20 * (1 + 2e-9)),
        # Mark 3 must miss mark 2, so here the two change places.
        ("outside", [13, 20], 20 * (1 + 2e-9), 20 * (1 + 5e-10)),
    ],
)
def test_rounding_alone_is_never_a_miss(rule, limit, inside, outside):
    """One reading of a limit, as in the other reports."""
    for value, verdict in ((inside, "passed"), (outside, "failed")):
        assert check._verdict(rule, value, value, 0, limit) == verdict


# ---------------------------------------------------------------------------
# After a build that says who is self-employed as main work
# ---------------------------------------------------------------------------

MAIN = "self_employed_main_work"
#: Every amount of self-employment that a rule gets or gives, typed here again.
AMOUNTS = (
    "belgium_self_employed_gross_professional_income",
    "belgium_self_employed_professional_expenses",
    "belgium_self_employed_selected_annual_social_contribution",
    "self_employed_contribution_before_corrections",
    "belgium_pit_article_289ter_activity_income",
    "belgium_pit_article_289ter_low_activity_income_credit",
    "belgium_pit_self_employment_supplied_low_activity_income_refundable_credit",
)


def _main_work(people, codes=None):
    """What such a build adds to the table. ``codes`` are each person's place."""

    def change(table):
        table[MAIN] = [person.get("main", False) for person in people]
        for name in AMOUNTS:
            if name not in table:
                table[name] = 0.0
        if codes is not None:
            table["pension_standin_class"] = codes

    return change


def test_main_work_counts_as_a_job_from_62_on():
    """In the step's queue, and in mark K."""
    people = [
        {"age": 61, "main": True, "pension": True, "calibrated": 60},
        {"age": 62, "main": True, "pension": True, "calibrated": 30},
        {"age": 64, "job": True, "pension": True, "calibrated": 6},
        {"age": 62, "calibrated": 900},
        {"age": 70, "main": True, "calibrated": 1},
        {"age": 63, "main": True, "record": "retirement", "calibrated": 1},
    ]
    codes = [12, 16, 16, 12, 2, 15]
    found = _report(people, change=_main_work(people, codes), state="who")
    line = _line(found, "K", "with_a_belgian_job_or_main_work")
    assert line["model"] == pytest.approx(100 * 36 / 96)
    assert "or, from 62 on, self-employment" in found["marks"]["K"]["label"]
    assert "from 62 on" in found["marks"]["K"]["note"]
    more = _by_name(found["without_a_mark"])
    assert more["pensioners_who_work"]["model"] == 96
    # At 62 without the main work, or at 61 with it, the place is another one.
    for place, code in ((1, 12), (0, 16), (5, 11)):
        wrong = [*codes]
        wrong[place] = code
        with pytest.raises(ValueError, match="that the step's rule doesn't give"):
            _report(people, change=_main_work(people, wrong), state="who")
    both = [{"age": 64, "job": True, "main": True}]
    with pytest.raises(ValueError, match="both a Belgian job and self-employment"):
        _report(both, change=_main_work(both, [16]), state="who")


def test_the_state_is_told_and_never_guessed():
    people = _country()
    with pytest.raises(ValueError, match="has no .'self_employed_main_work'"):
        _report(people, state="who")
    with pytest.raises(ValueError, match="The state is 'off', but the person table"):
        _report(people, change=_main_work(people))
    with pytest.raises(ValueError, match="The state must be 'off' or 'who'"):
        _report(people, state=None)
    owes = [{**people[0], "owed": 0.01}, *people[1:]]
    with pytest.raises(ValueError, match="isn't zero for everybody"):
        _report(owes, change=_main_work(owes), state="who")


@pytest.mark.parametrize("name", AMOUNTS)
def test_both_tables_of_that_state_need_every_amount_at_zero(name):
    """Without the column nobody can know that the rules got no self-employment."""
    assert set(AMOUNTS) == set(report.SELF_EMPLOYED_AMOUNTS)
    people = _taxed()
    add = _main_work(people)
    off = _off(people, 3_400)
    add(off)

    def tables(change, without_credits):
        """The change goes into one of the two tables. The other one is right."""

        def main(table):
            add(table)
            if not without_credits:
                change(table)

        other = off.copy()
        if without_credits:
            change(other)
        return {"change": main, "credits_off": other, "state": "who"}

    def drop(table):
        table.drop(columns=name, inplace=True)

    def one_cent(table):
        table.loc[0, name] = 0.01

    _report(people, **tables(lambda _: None, False))
    for without_credits, label in ((False, "person"), (True, "pension_credits_off")):
        with pytest.raises(ValueError, match=f"the {label} table has no .'{name}'"):
            _report(people, **tables(drop, without_credits))
        with pytest.raises(ValueError, match=f"the {label} table, {name} isn't zero"):
            _report(people, **tables(one_cent, without_credits))


def test_the_run_without_credits_must_be_of_the_same_state():
    people = _taxed()
    off = _off(people, 3_400)
    message = "the pension_credits_off table"
    with pytest.raises(ValueError, match=f"'who', but {message} has no"):
        _report(people, change=_main_work(people), state="who", credits_off=off)
    _main_work(people)(off)
    with pytest.raises(ValueError, match=f"'off', but {message} holds"):
        _report(people, credits_off=off)


def test_us_profits_count_for_nothing_in_that_state():
    """The rules get none, so a pension alone decides which tax file counts."""
    person = {"pension": True, "nonfarm": 9_000, "calibrated": 1}
    person |= {"tax_p": 1_000, "tax_s": 2_000, "total": 1_000}
    found = _report([person], change=_main_work([person]), state="who")
    more = _by_name(found["without_a_mark"])
    assert more["pensioners_who_work"]["model"] == 0
    # In another build the larger of the two taxes counts for this person.
    with pytest.raises(ValueError, match="isn't what the step's rule gives"):
        _report([person])
    # Nobody may quote a tax total of this state, from an internal report neither.
    assert found["notice"] == "Internal: not for publication"
    for mark in found["tax"]["marks"].values():
        for line in mark["lines"]:
            assert line.keys() == {"name", "published", "limit", "verdict"}
    assert any("nobody may quote a total" in note for note in found["notes"])


def _numbers(item):
    return {
        value
        for _, value in _leaves(item)
        if isinstance(value, float | int) and not isinstance(value, bool)
    }


def test_the_public_report_of_that_state_holds_verdicts_only():
    people = _country()
    given = {"change": _main_work(people), "state": "who", "job_rates": _job_rates()}
    full, public = _report(people, **given), _report(people, internal=False, **given)
    assert public["notice"].startswith("Verdicts only")
    assert public.keys() == {"notice", "state", "notes", "marks", "tax"}
    assert public["tax"].keys() == full["tax"].keys()
    fixed = set()
    for part in (("marks",), ("tax", "marks")):
        whole, shown = full, public
        for key in part:
            whole, shown = whole[key], shown[key]
        assert shown.keys() == whole.keys()
        assert list(_verdicts(shown)) == list(_verdicts(whole))
        for name, mark in shown.items():
            if name in ("M1", "M2", "M3", "M6"):
                assert mark == whole[name]
                assert not _numbers(mark)
                continue
            for line, beside in zip(mark["lines"], whole[name]["lines"], strict=True):
                assert line.keys() == {"name", "published", "limit", "verdict"}
                fixed |= _numbers([beside["published"], beside["limit"]])
    assert _numbers(public) == fixed
    assert HIDDEN not in json.dumps(public)


def _spread(large, count, name="calibrated", **sources):
    """One household of weight ``large`` and ``count`` of weight 1, all under 60."""
    people = [{"age": 40, name: large}] + [{"age": 40}] * count
    return _report(people, amounts=False, **sources)


def test_the_weights_mark_reads_both_limits():
    # (5 + 3,990) squared over 25 + 3,990 is 3,975.1.
    found = _spread(5, 3_990)
    assert _line(found, "weights", "effective_sample")["model"] == pytest.approx(
        3_995**2 / 4_015
    )
    assert _line(found, "weights", "largest_to_median")["model"] == 5
    assert found["marks"]["weights"]["verdict"] == "passed"
    assert _missed(_spread(5.01, 3_990), "weights") == ["largest_to_median"]
    assert _missed(_spread(1, 2_999), "weights") == []
    assert _missed(_spread(1, 2_998), "weights") == ["effective_sample"]
    # The starting weights don't decide.
    found = _spread(5.01, 3_990, name="starting")
    assert found["marks"]["weights"]["verdict"] == "passed"
    line = _line(found, "weights", "largest_to_median")
    assert (line["model"], line["at_starting_weights"]) == (1, 5.01)


def test_copies_of_one_household_add_up_in_the_weights_mark():
    people = [{"age": 40}] * 6
    table = _table(people, amounts=False)
    # Six copies of one household and none of the others.
    household = _households(table, sources=["a"] * 4 + ["b", "c"])
    found = _report(people, amounts=False, household=household)
    assert _line(found, "weights", "largest_to_median")["model"] == 4
    assert _line(found, "weights", "effective_sample")["model"] == pytest.approx(2)
    # The line on one household is withheld, with its verdict kept.
    found = _report(people, amounts=False, household=household, internal=False)
    line = _line(found, "weights", "largest_to_median")
    assert (line["model"], line["at_starting_weights"]) == (HIDDEN, HIDDEN)
    household = household.drop(columns="source_household_id")
    found = _report(people, amounts=False, household=household)
    assert found["marks"]["weights"]["verdict"] == "not measured"


@pytest.mark.parametrize(
    ("good", "bad", "verdict"),
    [("calibrated", "starting", "passed"), ("starting", "calibrated", "failed")],
)
def test_the_marks_read_calibrated_weights(good, bad, verdict):
    """At bad weights, everybody weighs the same."""
    people = _country(good)
    # At bad weights 1 of 2 pensioners of 60 to 64 has a job.
    people += [
        {
            "age": 60,
            "pension": True,
            "job": True,
            "record": "retirement",
            good: 0,
            bad: 9e3,
        }
    ]
    found = _report(people)
    for name in ("I", "J", "K"):
        assert found["marks"][name]["verdict"] == verdict
    distance = _line(found, "widowed_women", "women")["distance"]
    assert (distance < 1e-9) is (verdict == "passed")
    line = _line(found, "I", "BE2")
    model, other = line["model"], line["at_starting_weights"]
    assert (model, other)[good == "starting"] == pytest.approx(18_000)
    # 12 pensioners, 5 of them in two parts, and 9,000 of the last.
    assert (model, other)[bad == "starting"] == pytest.approx(9_017)


def test_the_us_records_alone_leave_out_the_fill_and_the_barred():
    people = [
        {"record": "retirement", "calibrated": 1},
        {"record": "survivor", "calibrated": 2, "pension": True},
        {"record": "no_reason", "calibrated": 4, "age": 62, "sex": "female"},
        {"record": "retirement", "calibrated": 8, "age": 64, "job": True},
        # No record that counts.
        {"calibrated": 16, "pension": True},
        {"record": "dependent", "calibrated": 32, "pension": True},
        {"record": "no_reason", "calibrated": 64, "age": 61},
        {"record": "retirement", "calibrated": 128, "age": 64, "status": "disabled"},
        {"record": "retirement", "calibrated": 256, "age": 59},
    ]
    lines = _by_name(_report(people)["us_records_alone"]["lines"])
    assert [line["model"] for line in lines.values()] == [15, 4, 11]
    assert {line["verdict"] for line in lines.values()} == {None}


def test_what_has_no_mark():
    people = [
        {"sex": "female", "pension": True, "calibrated": 1, "partner": 2, "home": 5},
        {"calibrated": 1, "partner": 1, "home": 5, "job": True, "pay": 7},
        {"sex": "female", "calibrated": 3},
        {"sex": "female", "calibrated": 40, "marital": "widowed"},
        {"age": 61, "pension": True, "calibrated": 1, "partner": 6, "home": 6},
        {"age": 64, "pension": True, "calibrated": 1, "partner": 5, "home": 6},
        {"age": 62, "pension": True, "calibrated": 2, "farm": -3},
        {
            "pension": True,
            "marital": "widowed",
            "calibrated": 2,
            "nonfarm": 5,
            "farm": 1,
        },
        {"pension": True, "calibrated": 6, "job": True, "pay": 5},
        {"calibrated": 8, "farm": -1},
        {"calibrated": 16},
    ]
    found = _report(people)
    lines = _by_name(found["without_a_mark"])

    def model(name):
        return lines[name]["model"]

    assert "married_women_from_65_with_a_pension" not in lines
    assert "of_pensioners_60_to_64_who_are_60_or_61" not in lines
    line = lines["widowed_among_men_pensioners_from_65"]
    assert (line["model"], line["published"]) == (pytest.approx(25), 11.4)
    # 2 with a loss, 2 with a profit and 6 with a job, of 13 pensioners.
    assert model("pensioners_who_work") == 10
    assert model("of_pensioners_who_work") == pytest.approx(1000 / 13)
    # 1 with a job and 8 with a loss, of 68 without a pension.
    assert model("from_65_without_a_pension_who_work") == 9
    assert model("of_people_from_65_without_a_pension_who_work") == pytest.approx(
        900 / 68
    )
    assert model("couples_with_one_pension") == 1
    assert model("people_with_a_pension_and_a_profit_or_loss") == 4
    months = "record_holders_with_us_payments_under_12_months"
    assert model(months) == "not measured"
    assert found["left_out_under_60"]["people"] == 40_049
    text = json.dumps(found)
    assert "never prints pensions by past occupation or education" in text
    assert "Civil servants rank too low" in text


def test_count_and_report_recover_the_36_sums_and_refuse_old_names():
    def pair(region, sex, band):
        offset = 100 * REGIONS.index(region) + 10 * SEXES.index(sex) + BANDS[band]
        return offset, 2 * offset + 1

    rates, old = _rates(pair), _rates(pair, old=True)
    assert (len(rates), len(old)) == (138, 72)
    pensioners, residents = check.published_counts(rates)
    for i, region in enumerate(REGIONS):
        for j, sex in enumerate(SEXES):
            for k, band in enumerate(BANDS):
                assert (pensioners[i, j, k], residents[i, j, k]) == pair(
                    region, sex, band
                )
    found = _report(_country(), rates=rates)
    for region in REGIONS:
        assert _line(found, "I", region)["published"] == sum(
            pair(region, sex, band)[0] for sex in SEXES for band in BANDS
        )
    for sex, band in product(SEXES, BANDS):
        count, people = map(
            sum, zip(*(pair(region, sex, band) for region in REGIONS), strict=True)
        )
        assert _line(found, "J", f"{sex}__{band}")["published"] == pytest.approx(
            100 * count / people
        )
    for wrong in (old, rates | old):
        _raises("lack|unexpected pension rows", rates=wrong)
        with pytest.raises(ValueError, match="lack|unexpected pension rows"):
            _report(_country(), rates=wrong)


def _women(status, paid, total, age):
    shared = {"sex": "female", "marital": status, "age": age}
    return [
        {**shared, "pension": True, "calibrated": paid},
        {**shared, "calibrated": total - paid},
    ]


def test_aims_use_two_age_mixes_and_disagreement_is_a_miss():
    women = []
    for age in (65, 70, 75, 80, 85):
        women += _women(
            "widowed", 0 if age == 65 else 100, 1 if age == 65 else 100, age
        )
        women += _women("married", 1 if age == 65 else 40, 1 if age == 65 else 100, age)
    # At model ages the first band hardly counts. At Belgian ages it is over
    # a tenth of widows, and a fifth of wives in these made-up rows.
    marks = _report(women)["marks"]
    for name in ("M1", "M2"):
        assert "aim" in marks[name]["label"]
        assert marks[name]["lines"] == [
            {"name": "model_ages", "verdict": "pass"},
            {"name": "belgian_ages", "verdict": "miss"},
        ]
        assert marks[name]["verdict"] == "miss"
        assert "age mix" in marks[name]["note"]
        assert not _numbers(marks[name])


def test_m1_uses_the_age_mix_of_widows_alone():
    women = []
    for age in (65, 70, 75, 80, 85):
        women += _women("widowed", 50 if age == 65 else 100, 100, age)
    # The first band has 43,456 of the 432,833 widows. Half of them missing
    # costs 5 points at Belgian ages, compared with 10 at model ages.
    mark = _report(women)["marks"]["M1"]
    assert [line["verdict"] for line in mark["lines"]] == ["miss", "pass"]
    assert mark["verdict"] == "miss"


@pytest.mark.parametrize(("short", "verdict"), [(5, "pass"), (5.0001, "miss")])
def test_m1_uses_the_exact_published_fraction(short, verdict):
    women = []
    for age in (65, 70, 75, 80, 85):
        women += _women("widowed", 423_443 - short * 432_833 / 100, 432_833, age)
    mark = _report(women)["marks"]["M1"]
    assert [line["verdict"] for line in mark["lines"]] == [verdict, verdict]
    assert mark["verdict"] == verdict


def test_m2_counts_separated_wives_and_reads_the_married_rows():
    women = []
    rates = _step_rates()
    for age in (65, 70, 75, 80, 85):
        women += _women("married", 50, 50, age)
        women += _women("separated", 0, 50, age)
        women += _women("divorced", 0, 1000, age)
    # Change only the benchmark for wives to 45%. Exactly 5 points passes.
    for name in rates:
        if name.startswith("pensionstat_") and name.endswith("__married"):
            rates[name] *= 45 / 40
    mark = _report(women, rates=rates)["marks"]["M2"]
    assert [line["verdict"] for line in mark["lines"]] == ["pass", "pass"]
    assert mark["verdict"] == "pass"
    assert _report(women)["marks"]["M2"]["verdict"] == "miss"


@pytest.mark.parametrize(("paid", "verdict"), [(50, "pass"), (51, "miss")])
def test_m3_counts_different_widows_through_64_only(paid, verdict):
    women = [
        {"sex": "female", "age": 64, "marital": "widowed", "pension": i < paid}
        for i in range(100)
    ]
    women += _women("widowed", 0, 10_000, 65)
    women += _women("divorced", 10_000, 10_000, 63)
    marks = _report(women)["marks"]
    assert "aim" in marks["M3"]["label"]
    assert marks["M3"]["verdict"] == verdict
    assert not _numbers(marks["M3"])
    assert marks["M1"]["lines"][0]["verdict"] == "miss"
    women[99]["seed"] = 99
    assert _report(women)["marks"]["M3"]["verdict"] == "not measured"


def test_m3_uses_its_own_rows_and_calibrated_weights():
    women = [
        {
            "sex": "female",
            "age": 60,
            "marital": "widowed",
            "pension": i < 50,
            "calibrated": 4 if i < 50 else 1,
        }
        for i in range(100)
    ]
    rates = _step_rates()
    for name in rates:
        if name.startswith("pensionstat_") and name.endswith("__widowed"):
            rates[name] *= 2
    assert _report(women, rates=rates)["marks"]["M3"]["verdict"] == "pass"
    assert _report(women)["marks"]["M3"]["verdict"] == "miss"


@pytest.mark.parametrize("who", [False, True])
@pytest.mark.parametrize("internal", [False, True])
def test_neither_protected_share_is_ever_printed(who, internal):
    people = _women("separated", 7, 43, 70) + _women("widowed", 5, 9, 70)
    people += [
        {"age": 61, "pension": True, "calibrated": 11},
        {"age": 62, "pension": True, "calibrated": 36},
    ]
    given = {"state": "who", "change": _main_work(people)} if who else {}
    found = _report(people, internal=internal, **given)
    text = json.dumps(found)
    assert "married_women_from_65_with_a_pension" not in text
    assert "of_pensioners_60_to_64_who_are_60_or_61" not in text
    for hidden in (100 * 7 / 43, 100 * 11 / 47):
        assert not np.isclose(list(_numbers(found)), hidden).any()
    assert "19.6%" in text
    assert PENSION_AIMS in found["notes"]
    assert "us_pension_" not in PENSION_AIMS
    assert "untested" in text and "mark M4, missed" in text
    assert "mostly an aim" in found["marks"]["I"]["label"]
    assert "-7.0%" in text and "+2.7%" in text


@pytest.mark.parametrize("internal", [False, True])
def test_m5_gives_the_published_share_only(internal):
    people = []
    for i in range(2_000):
        common = {"home": i + 1, "calibrated": 1 if i < 1000 else 3}
        people += [
            {**common, "age": 75, "pension": True, "partner": 2 * i + 2},
            {
                **common,
                "age": 64,
                "sex": "female",
                "pension": i >= 1000,
                "partner": 2 * i + 1,
            },
        ]
    found = _report(people, internal=internal)["marks"]["M5"]
    assert found["verdict"] is None and "weak check" in found["label"]
    assert found["lines"] == [
        {
            "name": "wife_without_a_pension",
            "published": pytest.approx(100 * 112_169 / 304_755),
            "limit": None,
            "verdict": None,
        }
    ]


def test_the_aims_read_belgiums_own_counts():
    """The published shares, typed: 72.4987% of wives and 79.3420% of young widows."""
    rates = {}
    for region, sex, (band, *_), group in pension_row_pairs():
        pairs = [PENSION_COUNTS[region, sex, band][code - 1] for code in group.codes]
        paid, people = map(sum, zip(*pairs, strict=True))
        key = region, sex, band, group.name
        rates[pensioners_name(*key)] = paid
        rates[pension_residents_name(*key)] = people

    def marks(wives, widows):
        women = [
            row
            for age in (65, 70, 75, 80, 85)
            for row in _women("married", wives, 100, age)
        ]
        # Nobody under 65 belongs in M1 or M2, and nobody from 65 in M3.
        women += _women("married", 0, 1e6, 64) + _women("widowed", 97.8, 100, 65)
        women += [
            {"sex": "female", "marital": "widowed", "age": 64, "calibrated": weight}
            | {"pension": paid}
            for paid, weight in ((True, widows), (False, 100 - widows))
            for _ in range(50)
        ]
        return _report(women, rates=rates)["marks"]

    for wives, verdict in ((67.49, "miss"), (67.51, "pass"), (77.49, "pass")):
        assert marks(wives, 80)["M2"]["verdict"] == verdict
    assert marks(77.51, 80)["M2"]["verdict"] == "miss"
    for widows, verdict in ((69.34, "miss"), (69.35, "pass"), (89.34, "pass")):
        assert marks(72, widows)["M3"]["verdict"] == verdict
    found = marks(72, 89.35)
    assert found["M3"]["verdict"] == "miss"
    assert "97.8%" in found["M1"]["passes_if"] and "72.5%" in found["M2"]["passes_if"]
    assert "79.3%" in found["M3"]["passes_if"]
    # M1 sees 97.8% at 65 and nobody older, so its second reading is missing.
    assert [line["verdict"] for line in found["M1"]["lines"]] == [
        "pass",
        "not measured",
    ]
    assert found["M1"]["verdict"] == "not measured"


@pytest.mark.parametrize("lost", ["column", "value"])
def test_the_report_needs_everybodys_seed(lost):
    def change(person):
        if lost == "column":
            del person["take_up_seed"]
        else:
            person["take_up_seed"] = person["take_up_seed"].astype("Int64")
            person.loc[0, "take_up_seed"] = pd.NA

    with pytest.raises(ValueError, match="everybody's take_up_seed"):
        _report([{"pension": True}, {}], change=change)


@pytest.mark.parametrize(
    ("share", "verdict"),
    [
        (90.42388, "miss"),
        (90.42389, "pass"),
        (96.42388, "pass"),
        (96.42389, "miss"),
        # Rounded to 6.57 points, the published gap would let this one pass.
        (96.43, "miss"),
    ],
)
def test_m6_includes_the_limits_and_never_shows_a_number(share, verdict):
    people = [
        {
            "marital": "never_married",
            "pension": i < 500,
            "age": 65,
            "calibrated": share if i < 500 else 100 - share,
        }
        for i in range(1000)
    ]
    people += [{"marital": "separated", "pension": True, "age": 65}]
    people += [{"marital": "never_married", "age": 64, "calibrated": 1e6}]
    for who, internal in product((False, True), repeat=2):
        given = {"state": "who", "change": _main_work(people)} if who else {}
        found = _report(people, internal=internal, **given)
        assert found["marks"]["M6"] == {"verdict": verdict}
    people[999]["seed"] = 999
    assert _report(people)["marks"]["M6"] == {"verdict": "not measured"}


def test_m6_reads_the_published_gap_from_the_counts():
    """By hand: never married men 74,852 of 83,437, husbands 698,127 of 719,689."""
    single, husbands = 100 * 74_852 / 83_437, 100 * 698_127 / 719_689
    # What all men's rates by region and age band would give the two groups.
    expected = {"single": 96.105201809485, "husbands": 96.822268615515}
    gap = (single - expected["single"]) - (husbands - expected["husbands"])
    assert report.published_men_gap() == pytest.approx(gap, abs=1e-8)
    assert report.published_men_gap() == pytest.approx(-6.576117094, abs=1e-8)


@pytest.mark.parametrize("other", [{"age": 70}, {"region": "BE3"}])
def test_m6_subtracts_all_mens_rate_in_the_same_region_and_band(other):
    # Never married men have 90%, against 95% including divorced men.
    # Husbands elsewhere have 100% against 100%. The adjusted gap is -5.
    people = [
        {"marital": "never_married", "age": 65, "pension": i < 900} for i in range(1000)
    ]
    people += [
        {"marital": "divorced", "age": 69, "pension": True, "calibrated": 1000},
        {"age": 65, "pension": True, **other},
    ]
    assert _report(people)["marks"]["M6"] == {"verdict": "pass"}
    people[-2]["sex"] = "female"
    assert _report(people)["marks"]["M6"] == {"verdict": "miss"}


def test_the_three_groups_of_self_employed_people():
    people = [
        # Under pension age, with a pension and a profit.
        {"age": 63, "pension": True, "nonfarm": 9, "owed": 100, "calibrated": 2},
        {"age": 63, "pension": True, "nonfarm": 9, "farm": -9, "calibrated": 3},
        # Past it, with a profit and no pension.
        {"nonfarm": 9, "owed": 200, "calibrated": 5},
        # Past it, with a pension, a profit and pay. The next has no pay.
        {
            "pension": True,
            "farm": 9,
            "pay": 1,
            "job": True,
            "owed": 300,
            "calibrated": 7,
        },
        {"pension": True, "farm": 9, "owed": 400, "calibrated": 11},
        {"age": 63, "farm": 9, "owed": 500, "calibrated": 13},
    ]
    groups = _report(people)["self_employed_contributions"]
    assert {
        name: (group["people"]["model"], group["contributions"]["model"])
        for name, group in groups.items()
    } == {
        "pension_and_profit_under_pension_age": (2, 200),
        "profit_and_no_pension_past_pension_age": (5, 1_000),
        "pension_profit_and_pay_past_pension_age": (7, 2_100),
    }
    assert "nothing under EUR 3,763.51" in json.dumps(groups)
    groups = _report(people, amounts=False)["self_employed_contributions"]
    assert {group["people"] for group in groups.values()} == {"not measured"}


def test_no_contributions_of_groups_that_must_be_empty():
    """With ``who`` the rules get no self-employment income, so a zero says nothing."""
    people = [
        {"age": 63, "pension": True, "calibrated": 2},
        {"calibrated": 5},
        {"pension": True, "pay": 1, "job": True, "calibrated": 7},
    ]
    found = _report(people, state="who", change=_main_work(people))
    assert found["notice"] == "Internal: not for publication"
    for group in found["self_employed_contributions"].values():
        assert group["people"] == group["contributions"] == "not measured"
        assert "missing_columns" not in group


# ---------------------------------------------------------------------------
# After a build: amounts and tax
# ---------------------------------------------------------------------------


def test_amounts_stand_beside_pensionstats():
    people = [
        {"pension": True, "monthly": 100_050, "calibrated": 3, "region": "BE1"},
        {"pension": True, "monthly": 300_000, "calibrated": 1, "starting": 3},
        {"pension": True, "monthly": 200_000, "calibrated": 2, "sex": "female"}
        | {"region": "BE3"},
        {"calibrated": 50},
    ]
    found = _report(people)["amounts"]
    lines = _by_name(found["lines"])
    assert [line["published"] for line in lines.values()] == [
        5_196,
        1_957.69,
        2_374.95,
        1_970.78,
        2_180.34,
        2_156.41,
    ]
    total = lines["total, EUR million a month"]
    assert total["model"] == pytest.approx((3 * 1_000.5 + 3_000 + 4_000) / 1e6)
    men = lines["average, male, EUR a month"]
    assert men["model"] == pytest.approx((3 * 1_000.5 + 3_000) / 4)
    assert men["at_starting_weights"] == pytest.approx((1_000.5 + 9_000) / 4)
    assert lines["average, female, EUR a month"]["model"] == 2_000
    assert lines["average, BE1, EUR a month"]["model"] == 1_000.5
    assert {line["verdict"] for line in lines.values()} == {None}
    assert "test only the mapping" in " ".join(found["notes"])
    off = _report(people, amounts=False)["amounts"]
    assert off["lines"] == "not measured"
    assert off["missing_columns"] == ["legal_pension_gross_monthly_cents"]


TAX_SHARES = {"BE1": 8.7, "BE2": 64.1, "BE3": 27.1}
REGIONAL = {"BE1": 0.32591, "BE2": 0.33257, "BE3": 0.33257}
COMMUNAL = 0.07


def _taxed(
    added=9.5e9,
    total=60e9,
    paid=2_200.0,
    shares=TAX_SHARES,
    regional_s=REGIONAL,
    regional_p=REGIONAL,
    name="calibrated",
):
    """In each region a worker who owes EUR 10,000 and a pensioner with EUR 20,000.

    The pensioner pays EUR 1,000 of contributions and ``paid`` of tax: 16% together.
    """
    people = []
    whole = sum(shares.values())
    for region, share in shares.items():
        part = share / whole
        rate = regional_s[region]
        state = 10_000 / ((1 + rate) * (1 + COMMUNAL))
        people.append(
            {
                "region": region,
                "age": 40,
                "pay": 50_000,
                "job": True,
                "communal": COMMUNAL,
                "state_s": state,
                "regional_s": state * rate,
                "tax_s": 10_000,
                "total": 10_000,
                name: (total - added) * part / 10_000,
            }
        )
        combined = (1 + regional_p[region]) * (1 + COMMUNAL)
        people.append(
            {
                "region": region,
                "pension": True,
                "yearly": 2_000_000,
                "withheld": 1_000,
                "communal": COMMUNAL,
                "state_p": paid / combined,
                "local_p": paid - paid / combined,
                "tax_p": paid,
                "total": paid,
                "credit": 5.0,
                name: added * part / paid,
            }
        )
    return people


TAX_RATES = {
    "regional": [
        {
            "region_nuts1": region,
            "first_income_year": 2017,
            "last_income_year": 2026,
            "rate": rate,
        }
        for region, rate in (("BE1", "32.591"), ("BE2", "33.257"), ("BE3", "33.257"))
    ]
}


def _job_rates(scale=1.0):
    """36,000 employees as a mean of four quarters, over 1,000 people a cell."""
    ages = [f"{first}_{first + 4}" for first in range(15, 70, 5)] + ["70_plus"]
    rates = {}
    for region, sex, age in product(("be1", "be2", "be3"), SEXES, ages):
        cell = f"{region}__{sex}__{age}"
        for quarter, employees in enumerate((380, 500, 500, 620), start=1):
            name = f"rsz_employees_by_residence_region_sex_age__{cell}__2025q{quarter}"
            rates[name] = employees * scale
        rates[f"statbel_residents_by_region_sex_job_age__{cell}"] = 1_000
    return rates


def _off(people, paid):
    """The run without the credits: more tax on the same pensions."""
    changed = [
        {**person, "tax_p": paid, "total": paid, "credit": 0.0}
        if person.get("pension")
        else person
        for person in people
    ]
    return _table(changed)


def test_income_pensions_withhold_breakdowns_with_both_tax_runs(capsys):
    from test_support.microcosm_build import be_self_employment_on as on
    from tools import build_be_transport_graph as builder

    people = _taxed()

    def activate(table):
        _main_work(people)(table)
        table[builder.SIDE_WORK_FLAG] = False
        table[builder.NET_INCOME] = 0.0
        table[builder.NET_CONTRIBUTION] = 0.0
        table[builder.HAS_PROFIT] = False

    credits_off = _off(people, 3400)
    activate(credits_off)
    for private in (False, True):
        found = _report(
            people,
            change=activate,
            state="income",
            internal=private,
            credits_off=credits_off,
            tax_rates=TAX_RATES,
            job_rates=_job_rates(),
        )
        assert found["state"] == "income" and found["tax"]["marks"]
        on.assert_income_disclosure(found)
    assert not capsys.readouterr().out


def _tax(people, **more):
    if "credits_off" not in more:
        more["credits_off"] = _off(people, 3_400)
    given = {"tax_rates": TAX_RATES, "job_rates": _job_rates()} | more
    return _report(people, **given)["tax"]


def _tax_verdicts(found):
    return {name: mark["verdict"] for name, mark in found["marks"].items()}


#: 5.05 million workers owe EUR 50.5 billion. So this many employees fit mark 6.
FIT = _job_rates(5.05e6 / 36_000)


def test_a_tax_table_that_fits_passes():
    found = _tax(_taxed(), job_rates=FIT)
    assert _tax_verdicts(found) == {
        "1": None,
        **dict.fromkeys("234567", "passed"),
        "8": "no limit yet",
    }
    assert found["before_reading"] == []
    assert found["missing_columns"] == []
    bank, eurostat = found["marks"]["1"]["lines"]
    assert bank["model"] == pytest.approx(60_000)
    assert (bank["published"], eurostat["published"]) == (67_345.3, 75_672.7)
    assert bank["over_published"] == pytest.approx(60_000 / 67_345.3)
    assert "isn't above 0.95" in bank["warning"]
    line = found["marks"]["2"]["lines"][0]
    assert (line["model"], line["published"]) == (pytest.approx(16), 15.8)
    # Without the credits: 1,000 and 3,400 of 20,000.
    assert found["marks"]["3"]["lines"][0]["model"] == pytest.approx(22)
    assert found["marks"]["4"]["lines"][0]["model"] == pytest.approx(9.5)
    assert found["marks"]["8"]["lines"][0]["model"] == pytest.approx(5)
    seventh = _by_name(found["marks"]["7"]["lines"])
    assert len(seventh) == 6
    assert seventh["BE1, pensioners"]["model"] == pytest.approx(32.591)
    assert seventh["BE3, everybody_else"]["model"] == pytest.approx(33.257)
    errors = " ".join(found["known_errors"])
    for words in ("EUR 1,168", "0.5% funeral levy", "2% lower", "marriage quotient"):
        assert words in errors


def test_a_total_above_95_percent_warns():
    # 0.95 of EUR 67,345.3 million is EUR 63,978.0 million.
    for total, words in (
        (63.97e9, "isn't above"),
        (63.99e9, "Look for a wrong reason"),
    ):
        found = _tax(_taxed(total=total))["marks"]["1"]
        assert words in found["lines"][0]["warning"]
        assert found["verdict"] is None


@pytest.mark.parametrize(
    ("paid", "verdict"),
    [(1_600, "passed"), (1_598, "failed"), (3_000, "passed"), (3_002, "failed")],
)
def test_mark_2_is_13_to_20_percent(paid, verdict):
    """EUR 1,000 of contributions and 1,600 of tax are 13% of 20,000."""
    people = _taxed(paid=float(paid))
    # Other income keeps these out, whatever they pay.
    for other in ({"pay": 1.0, "job": True}, {"farm": -1.0}, {"nonfarm": 1.0}):
        people.append(
            {**people[3], "calibrated": 1e6, **other} | {"tax_p": 9e3, "total": 9e3}
        )
    assert _tax(people)["marks"]["2"]["verdict"] == verdict


@pytest.mark.parametrize(
    ("paid", "verdict"), [(3_002, "passed"), (2_998, "failed"), (1_598, "passed")]
)
def test_mark_3_must_miss_mark_2(paid, verdict):
    people = _taxed()
    found = _tax(people, credits_off=_off(people, float(paid)))
    assert found["marks"]["3"]["verdict"] == verdict
    told = any("nothing shows that mark 2" in note for note in found["before_reading"])
    assert told == (verdict == "failed")


@pytest.mark.parametrize(
    ("added", "verdict"),
    [
        (8.001e9, "passed"),
        (7.999e9, "failed"),
        (10.999e9, "passed"),
        (11.001e9, "failed"),
    ],
)
def test_mark_4_is_8_to_11_billion(added, verdict):
    assert _tax(_taxed(added=added))["marks"]["4"]["verdict"] == verdict


def test_the_added_tax_takes_off_what_the_other_file_had():
    people = _taxed()
    # EUR 1,000 each of tax that the self-employed file had already.
    for person in people:
        if person.get("pension"):
            person["tax_s"] = 1_000
    found = _tax(people)["marks"]["4"]["lines"][0]["model"]
    assert found == pytest.approx(9.5 * 1_200 / 2_200)


@pytest.mark.parametrize(
    ("flanders", "missed"),
    [(64.1, []), (67.0, []), (67.2, ["BE2"]), (61.0, ["BE2"])],
)
def test_mark_5_holds_each_regions_share(flanders, missed):
    rest = (100 - flanders) / (100 - 64.1)
    shares = {"BE1": 8.7 * rest, "BE2": flanders, "BE3": 27.2 * rest}
    found = _tax(_taxed(shares=shares))
    assert _missed(found, "5") == missed
    line = _line(found, "5", "BE2")
    assert line["model"] == pytest.approx(flanders)


@pytest.mark.parametrize(
    ("scale", "verdict"),
    [(1.049, "passed"), (1.051, "failed"), (0.951, "passed"), (0.949, "failed")],
)
def test_mark_6_gates_mark_1(scale, verdict):
    people = [{"pay": 1.0, "job": True, "age": 40, "calibrated": 36_000 * scale}]
    people += [{"age": 40, "calibrated": 9_000}]
    found = _report(people, amounts=False, job_rates=_job_rates())["tax"]
    line = _line(found, "6", "people_with_pay")
    assert line["published"] == pytest.approx(36_000)
    assert found["marks"]["6"]["verdict"] == verdict
    assert "gate" in found["marks"]["6"]["label"]
    told = any("Don't read mark 1" in note for note in found["before_reading"])
    assert told == (verdict == "failed")


@pytest.mark.parametrize("which", ["regional_s", "regional_p"])
def test_mark_7_reads_the_rate_to_a_thousandth_of_a_percent(which):
    name = {"regional_s": "everybody_else", "regional_p": "pensioners"}[which]
    for move, missed in ((0.0000049, []), (0.000006, [f"BE1, {name}"])):
        rates = {**REGIONAL, "BE1": REGIONAL["BE1"] + move}
        assert _missed(_tax(_taxed(**{which: rates})), "7") == missed
    # Brussels at Flanders' rate.
    rates = {**REGIONAL, "BE1": REGIONAL["BE2"]}
    assert _missed(_tax(_taxed(**{which: rates})), "7") == [f"BE1, {name}"]


@pytest.mark.parametrize(
    ("good", "bad", "verdict"),
    [("calibrated", "starting", "passed"), ("starting", "calibrated", "failed")],
)
def test_the_tax_marks_read_calibrated_weights(good, bad, verdict):
    """At bad weights everybody weighs 1, but a pensioner without tax weighs more."""
    people = _taxed(name=good)
    people += [{"pension": True, "yearly": 2_000_000, "credit": 5.0, good: 0, bad: 50}]
    off = _off(people, 3_400)
    off.loc[len(off) - 1, [TAX["tax_p"], TAX["total"]]] = 0.0
    found = _tax(people, job_rates=FIT, credits_off=off)
    verdicts = _tax_verdicts(found)
    for name in "2456":
        assert verdicts[name] == verdict
    line = found["marks"]["4"]["lines"][0]
    fits = (line["model"], line["at_starting_weights"])[good == "starting"]
    assert fits == pytest.approx(9.5)


def test_tax_that_nobody_measured_says_so():
    people = _country()
    found = _report(people, amounts=False)["tax"]
    assert set(_tax_verdicts(found).values()) == {"not measured"}
    assert len(found["missing_columns"]) == 11
    assert any("Mark 2 is not measured" in note for note in found["before_reading"])
    found = _tax(_taxed(), credits_off=None, tax_rates=None, job_rates=None)
    verdicts = _tax_verdicts(found)
    assert {name for name in verdicts if verdicts[name] == "not measured"} == set("367")


def test_the_income_that_one_tax_file_leaves_out():
    shared = {"pension": True, "yearly": 1_000_000}
    people = [
        {**shared, "nonfarm": 300, "tax_p": 9, "tax_s": 5, "total": 9, "calibrated": 2},
        {**shared, "farm": -50, "tax_p": 9, "total": 9, "calibrated": 3},
        # Equal totals go to P, and a higher S to S.
        {**shared, "nonfarm": 7, "tax_p": 5, "tax_s": 5, "total": 5},
        {**shared, "nonfarm": 4e4, "tax_p": 5, "tax_s": 8, "total": 8, "file": "S"},
    ]
    found = _report(people)["income_left_out"]
    assert found["self_employment_profit_left_out"]["model"] == 607
    assert found["self_employment_loss_left_out"]["model"] == -150
    assert found["pension_left_out"]["model"] == 10_000


# ---------------------------------------------------------------------------
# After a build: another reading of civil servants
# ---------------------------------------------------------------------------


def _alternative():
    women = [1_000 * (band + 1) for band in range(26)]
    men = [1_000 * (26 - band) for band in range(26)]
    given = {
        "bands": {"female": women, "male": men},
        "removed": {"female": 0.25, "male": 0.5},
        "tail": {"female": 10, "male": 10},
        "without": {"female": 300_000, "male": 200_000},
        "civil_servants": {
            "female": [
                ("BE1", "65_69", 40_000, 2_950),
                ("BE2", "70_74", 60_000, 3_050),
            ],
            "male": [("BE1", "65_69", 50_000, 7_000), ("BE3", "60_64", 0, None)],
        },
    }
    main = {
        sex: (
            pension_band_weights(
                np.array(given["bands"][sex], dtype=float),
                given["without"][sex],
                with_civil,
                given["removed"][sex],
                stretch,
                10,
            )
            @ np.array(given["bands"][sex], dtype=float)
        ).tolist()
        for sex, with_civil, stretch in (("female", 1e5, 1.5), ("male", 5e4, 1.25))
    }
    return given, main


def test_the_alternative_puts_civil_servants_at_their_average():
    given, main = _alternative()
    assert sum(main["female"]) == pytest.approx(400_000)
    found = report.civil_service_alternative(**given, main=main)
    women, men = found["values"]["female"], found["values"]["male"]
    assert len(women) == len(men) == 49
    assert women[23] == pytest.approx(61_052.63, abs=0.005)
    assert women[24] == pytest.approx(81_929.82, abs=0.005)
    # 6,000 of 342,000 under EUR 1,000, after a quarter was taken out.
    assert women[7] == pytest.approx(300_000 * 6_000 / 342_000)
    assert women[8] == pytest.approx(300_000 * 9_000 / 342_000)
    # The open band: 26,000 of 342,000, and (3,125 / 6,000) to the 10th above 6,000.
    top = 300_000 * 26_000 / 342_000
    assert women[48] == pytest.approx(top * (3_125 / 6_000) ** 10)
    assert women[25] == pytest.approx(top * (1 - (3_125 / 3_250) ** 10))
    assert sum(women) == pytest.approx(400_000)
    assert men[48] > 50_000
    assert sum(men) == pytest.approx(250_000)
    # The median: 200,000 of 400,000. Bands 0 to 20 hold 222,000 of the 342,000, which
    # is 194,736.84 of the 300,000. Band 21 holds 22,000, which is 19,298.25.
    half = 125 * (21 + (200_000 - 194_736.84) / 19_298.25)
    middle = found["percentiles"]["female"]["p50"]
    assert middle["alternative"] == pytest.approx(half, abs=0.001)
    assert middle["moves_by"] == pytest.approx(half - middle["step"], abs=0.001)
    assert set(found["percentiles"]["female"]) == {"p10", "p50", "p90"}
    # Four of five men in the lower bands, and one of five above EUR 6,000.
    high = 1 - (0.9 * 250_000 - (250_000 - men[48])) / men[48]
    assert found["percentiles"]["male"]["p90"]["alternative"] == pytest.approx(
        6_000 * high ** (-1 / 10)
    )


def test_the_alternative_without_the_steps_values_measures_no_move():
    given, _ = _alternative()
    found = report.civil_service_alternative(**given)
    assert found["percentiles"]["male"]["p10"]["moves_by"] == "not measured"
    given["civil_servants"]["male"] = [("BE1", "65_69", 1, 9)] * 2
    with pytest.raises(ValueError, match="comes twice"):
        report.civil_service_alternative(**given)


# ---------------------------------------------------------------------------
# After a build: small groups
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("rows", "shown"), [(999, False), (1_000, True)])
def test_the_report_withholds_figures_under_1000_rows(rows, shown):
    """Pensioners of one cell. The weights add up to far more than 1,000 either way."""
    person = {
        **{"pension": True, "record": "retirement", "calibrated": 5, "starting": 7},
        **{"yearly": 2_400_000, "withheld": 100, "tax_p": 50, "total": 50, "age": 64},
        **{"nonfarm": 0, "pay": 0},
    }
    people = [person] * rows
    full, found = _report(people), _report(people, internal=False)

    def places(name):
        yield from full["marks"][name]["lines"]

    pairs = [
        (_line(full, *at), _line(found, *at))
        for at in (
            ("I", "BE2"),
            ("J", "male__60_64"),
            ("K", "with_a_belgian_job"),
            ("K", "employed_at_the_us_interview"),
        )
    ]
    pairs += zip(
        full["us_records_alone"]["lines"][:1],
        found["us_records_alone"]["lines"],
        strict=False,
    )
    pairs += zip(full["amounts"]["lines"][:1], found["amounts"]["lines"], strict=False)
    for name in ("1", "2", "4", "8"):
        pairs += zip(
            full["tax"]["marks"][name]["lines"],
            found["tax"]["marks"][name]["lines"],
            strict=True,
        )
    for whole, line in pairs:
        assert whole["model"] not in (HIDDEN, "not measured")
        for key in ("model", "at_starting_weights"):
            assert line[key] == (whole[key] if shown else HIDDEN)
        assert line["published"] == whole["published"]
        assert line["verdict"] == whole["verdict"]
    assert _line(full, "I", "BE2")["model"] == 5 * rows
    line = found["tax"]["marks"]["1"]["lines"][0]
    assert (
        (line["warning"] == HIDDEN) == (line["over_published"] == HIDDEN) == (not shown)
    )
    # Nobody at all is in BE1, and that is no secret.
    assert _line(found, "I", "BE1")["model"] == 0
    assert list(_verdicts(found)) == list(_verdicts(full))


def _crowd(*groups):
    return [person for size, person in groups for _ in range(size)]


@pytest.mark.usefixtures("small_is_under_10")
@pytest.mark.parametrize(
    ("sizes", "shown"),
    [
        ((10, 10, 10), ["BE1", "BE2", "BE3"]),
        # The country's total is shown, so BE3 would follow from BE2.
        ((20, 15, 9), ["BE1"]),
        # The country less BE1 is six people.
        ((20, 3, 3), []),
        ((20, 5, 5), ["BE1"]),
    ],
)
def test_a_total_cannot_give_a_withheld_region_back(sizes, shown):
    people = _crowd(
        *(
            (size, {"region": region, "pension": True, "record": "retirement"})
            for size, region in zip(sizes, REGIONS, strict=True)
        )
    )
    found = _report(people, internal=False)
    assert found["us_records_alone"]["lines"][0]["model"] == sum(sizes)
    lines = found["marks"]["I"]["lines"]
    assert [line["name"] for line in lines if line["model"] != HIDDEN] == shown
    amounts = _by_name(found["amounts"]["lines"])
    assert amounts["total, EUR million a month"]["model"] != HIDDEN
    seen = [
        r for r in REGIONS if amounts[f"average, {r}, EUR a month"]["model"] != HIDDEN
    ]
    assert seen == shown


@pytest.mark.usefixtures("small_is_under_10")
def test_a_total_cannot_give_two_small_bands_together():
    """Men less two bands of 20 less a third are the 6 people of the last two."""
    person = {"pension": True, "record": "retirement"}
    sizes = {60: 20, 65: 20, 70: 20, 75: 3, 80: 3}
    people = _crowd(*((size, {**person, "age": age}) for age, size in sizes.items()))
    found = _report(people, internal=False)
    assert found["us_records_alone"]["lines"][2]["model"] == 66
    lines = _by_name(found["marks"]["J"]["lines"])
    shown = [
        name
        for name, line in lines.items()
        if line["model"] not in (HIDDEN, "not measured")
    ]
    assert shown == ["male__60_64", "male__65_69"]


@pytest.mark.usefixtures("small_is_under_10")
def test_a_share_is_withheld_for_the_few_it_leaves_out():
    def mark_k(with_a_job, without):
        shared = {"age": 60, "pension": True}
        people = _crowd((with_a_job, {**shared, "job": True}), (without, shared))
        found = _report(people, internal=False)
        return _line(found, "K", "with_a_belgian_job")["model"]

    assert mark_k(10, 10) == 50
    assert mark_k(9, 30) == mark_k(30, 9) == HIDDEN
    assert mark_k(0, 30) == 0


@pytest.mark.usefixtures("small_is_under_10")
def test_tax_that_few_people_pay_is_withheld():
    """Thirty people in Brussels have a pension, and nine of them owe tax."""

    def total(payers):
        people = _crowd(
            (payers, {"pension": True, "tax_p": 5, "total": 5}), (30, {"pension": True})
        )
        found = _report(people, internal=False)["tax"]["marks"]
        return found["1"]["lines"][0]["model"], found["4"]["lines"][0]["model"]

    assert total(9) == (HIDDEN, HIDDEN)
    assert HIDDEN not in total(10)


@pytest.mark.usefixtures("small_is_under_10")
@pytest.mark.parametrize("seed", range(6))
def test_a_withheld_figure_is_nowhere_else_in_the_file(seed):
    """Odd weights give every figure its own value, so a leak can be recognised."""
    random = np.random.default_rng(seed)
    people = []
    for region, sex, age in product(REGIONS, SEXES, (60, 64, 70, 88)):
        for pension in (True, False):
            for _ in range(random.choice([0, 1, 3, 9])):
                people.append(
                    {
                        **{"region": region, "sex": sex, "age": age},
                        **{"pension": pension, "job": bool(random.random() < 0.3)},
                        "record": "retirement" if random.random() < 0.7 else "none",
                        "marital": "widowed" if random.random() < 0.3 else "married",
                        "farm": float(random.integers(0, 2) * 100),
                        "starting": random.random() + 1,
                        "calibrated": random.random() + 1,
                        "monthly": int(random.integers(1e5, 3e5)),
                        "withheld": 100.0 * pension,
                        "tax_p": (tax := float(random.integers(200, 900)) * pension),
                        "total": tax,
                        "credit": 0.0,
                    }
                )
    full, found = _report(people), _report(people, internal=False)
    whole, cut = dict(_leaves(full)), dict(_leaves(found))
    assert whole.keys() == cut.keys()
    hidden = [path for path, value in cut.items() if value == HIDDEN]
    shown = [value for value in cut.values() if isinstance(value, float)]
    # Some of each, or the test says nothing.
    assert len(hidden) > 25 and len(shown) > 40
    for path in hidden:
        value = whole[path]
        # Nobody, or everybody: the distance then follows from the published figure.
        if path[-1] == "distance" and whole[(*path[:-1], "model")] in (0, 100):
            continue
        if isinstance(value, float) and value not in (0, 100):
            assert not np.isclose(shown, value, rtol=1e-12, atol=0).any(), path
    # Each line is hidden whole: the model, the distance and the other weights.
    for path in hidden:
        for key in ("model", "distance", "at_starting_weights"):
            beside = cut.get((*path[:-1], key), None)
            assert beside is None or beside == HIDDEN or "warning" in path
    # Nothing else changed, and every verdict stays.
    differs = [path for path in cut if cut[path] != whole[path]]
    assert set(differs) == {*hidden, ("notice",)}
    assert list(_verdicts(found)) == list(_verdicts(full))


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def _set(column, value, row=0):
    def change(table):
        table[column] = table[column].astype(object)
        table.loc[row, column] = value

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_set("region_nuts1", "x"), "unknown region or sex"),
        (_set("sex", "x"), "unknown region or sex"),
        (_set("legal_marital_status", "x"), "unknown legal_marital_status"),
        (
            _set("us_pension_record", "disability"),
            "Some people have an unknown us_pension",
        ),
        (_set("age", 59), "Some people under 60 have a pension"),
        (_set("pension_standin_class", 2), "Some people have a pension_standin_class"),
        (_set("receives_legal_pension", None), "receives_legal_pension has empty"),
        (_set("person_id", 2), "holds somebody twice"),
        (_set("partner_person_id", 2), "partner doesn't name them back"),
        (_set("legal_pension_gross_monthly_cents", 0), "In some rows, receives_legal"),
        (_set("legal_pension_gross_annual_cents", 0), "In some rows, receives_legal"),
        (_set("individual_income_tax_total", 5.0), "In some rows, individual_income"),
        (_set("income_tax_file", "S"), "In some rows, individual_income_tax_total or"),
    ],
)
def test_the_report_refuses(change, message):
    with pytest.raises(ValueError, match=message):
        _report(_country(), change=change)


def test_the_run_without_credits_must_be_that_run():
    people = _taxed()

    def refuses(message, table):
        with pytest.raises(ValueError, match=message):
            _tax(people, credits_off=table)

    refuses("has rows with a .*article_153", _table(people))
    off = _off(people, 3_400)
    refuses("lacks", off.drop(columns="income_tax_file"))
    refuses("another person_id", off.iloc[::-1])
    refuses(
        "another legal_pension_gross_annual",
        off.assign(legal_pension_gross_annual_cents=1),
    )


def test_weights_and_households_must_fit():
    people = _country()
    ones = np.ones(len(people))
    with pytest.raises(ValueError, match="calibrated weights must hold one number"):
        _report(people, calibrated=ones[1:])
    with pytest.raises(ValueError, match="starting weights holds a negative"):
        _report(people, starting=-ones)
    with pytest.raises(ValueError, match="each person's household once"):
        _report(people, household=_households(_table(people)).iloc[1:])
    pair = [{"home": 1, "calibrated": 1}, {"home": 1, "calibrated": 2}]
    with pytest.raises(ValueError, match="one household have different weights"):
        _report(pair)


# ---------------------------------------------------------------------------
# The commands
# ---------------------------------------------------------------------------


def _saved(folder, tables, documents):
    arguments = []
    for name, table in tables.items():
        table.to_parquet(folder / f"{name}.parquet")
        arguments += [f"--{name}", str(folder / f"{name}.parquet")]
    for name, document in documents.items():
        (folder / f"{name}.json").write_text(json.dumps(document))
        arguments += [f"--{name}", str(folder / f"{name}.json")]
    return arguments


def _writes(tool, function, arguments, folder, expected, monkeypatch, capsys):
    """Both files, their first words, and that no file is ever overwritten."""
    before = set(folder.iterdir())
    out, everything = folder / "report.out", folder / "internal.out"
    tool.main([*arguments, "--out", str(out)])
    assert set(folder.iterdir()) - before == {out}
    text = out.read_text()
    assert json.loads(text) == json.loads(json.dumps(expected(False)))
    assert HIDDEN in text and "not for publication" not in text
    assert text.startswith('{\n  "notice": "Figures for 1 to 999 surveyed people')

    tool.main([*arguments, "--internal", "--out", str(everything)])
    text = everything.read_text()
    assert json.loads(text) == json.loads(json.dumps(expected(True)))
    assert text.startswith('{\n  "notice": "Internal: not for publication"')
    assert next(iter(json.loads(text).values())) == "Internal: not for publication"
    assert f'"{HIDDEN}"' not in text

    made = out.read_bytes()
    with pytest.raises(SystemExit):
        tool.main([*arguments, "--out", str(out)])
    assert "exists already" in capsys.readouterr().err
    assert out.read_bytes() == made
    late = folder / "late.out"

    def slow(*_, **__):
        late.write_text("somebody else's")
        return {}

    with monkeypatch.context() as patch:
        patch.setattr(tool, function, slow)
        with pytest.raises(FileExistsError):
            tool.main([*arguments, "--out", str(late)])
    assert late.read_text() == "somebody else's"


def test_the_count_writes_one_new_file(tmp_path, monkeypatch, capsys):
    person, household = _us(_us_cells(lambda *_: 0.5))
    arguments = _saved(
        tmp_path, {"person": person, "household": household}, {"rates": _us_rates()}
    )
    arguments += ["--source-version", "made up", "--source-date", "2026-12-25"]

    def expected(internal):
        return check.pension_counts(
            person, household, rates=_us_rates(), source=SOURCE, internal=internal
        )

    _writes(check, "pension_counts", arguments, tmp_path, expected, monkeypatch, capsys)


def test_the_report_writes_one_new_file(tmp_path, monkeypatch, capsys):
    people = _taxed()
    person, off = _table(people), _off(people, 3_400)
    given, main = _alternative()
    weights = pd.DataFrame(
        {
            "person_id": person["person_id"],
            "starting": 2.0,
            "calibrated": [row["calibrated"] for row in people],
        }
    )
    documents = {
        "rates": _step_rates(),
        "tax-rates": TAX_RATES,
        "job-rates": FIT,
        "alternative": {**given, "main": main},
    }
    tables = {
        "person": person,
        "household": _households(person),
        # The weights' own order doesn't matter.
        "weights": weights.iloc[::-1],
        "credits-off": off,
    }
    arguments = _saved(tmp_path, tables, documents)

    def expected(internal):
        return report.pensions_report(
            person,
            _households(person),
            starting=np.full(len(person), 2.0),
            calibrated=weights["calibrated"].to_numpy(),
            rates=documents["rates"],
            credits_off=off,
            tax_rates=TAX_RATES,
            job_rates=FIT,
            alternative=documents["alternative"],
            state="off",
            internal=internal,
        )

    # Nothing is written before somebody says the state, or with the wrong one.
    out = tmp_path / "report.out"
    with pytest.raises(SystemExit):
        report.main([*arguments, "--out", str(out)])
    with pytest.raises(ValueError, match="The state is 'who', but the person table"):
        report.main([*arguments, "--state", "who", "--out", str(out)])
    assert not out.exists()
    arguments += ["--state", "off"]
    _writes(
        report, "pensions_report", arguments, tmp_path, expected, monkeypatch, capsys
    )
    # Published counts aren't surveyed people, so the alternative is always whole.
    values = json.loads((tmp_path / "report.out").read_text())
    assert HIDDEN not in json.dumps(values["civil_service_alternative"])
