"""The report on Belgium's job step, on small tables worked out by hand.

Every person, weight and rate here is made up. The published figures are the ones that
the marks compare with. No build of Belgium has been measured.
"""

from __future__ import annotations

import gzip
import json
from copy import deepcopy
from itertools import product

import numpy as np
import pandas as pd
import pytest

from test_support.paths import paths_for
from tools import report_be_jobs as report
from tools import report_be_work_income as income

T17 = (
    paths_for("microcosm-build").tests
    / "fixtures/be_rsz_t17_daily_wage_2025q1_q4.jsonl.gz"
)
AGES = {
    **{f"{first}_{first + 4}": first for first in range(15, 70, 5)},
    "70_plus": 70,
}
CELLS = list(product(("BE1", "BE2", "BE3"), ("male", "female"), AGES))
#: EUR 200 a day over 224.1 days, and one cent less.
HIGH, LOW = 44_820.0, 44_819.99
CONTRIBUTIONS = "belgium_self_employed_selected_annual_social_contribution"


def _rates(**changes):
    """In every cell 500 employees, as a mean of four quarters, over 1,000 people."""
    rates = {}
    for region, sex, age in CELLS:
        cell = f"{region.lower()}__{sex}__{age}"
        for quarter, employees in enumerate((380, 500, 500, 620), start=1):
            name = f"rsz_employees_by_residence_region_sex_age__{cell}__2025q{quarter}"
            rates[name] = employees
        rates[f"statbel_residents_by_region_sex_job_age__{cell}"] = 1_000
    return rates | changes


def _table(people, run="main"):
    """The person table of one run. A dictionary gives a run its own value."""

    def value(person, name, usual):
        found = person.get(name, usual)
        return found[run] if isinstance(found, dict) else found

    ids = range(1, len(people) + 1)
    pay = [float(value(person, "pay", 0)) for person in people]
    return pd.DataFrame(
        {
            "person_id": list(ids),
            "person_household_id": [
                person.get("home", 1_000 + id_)
                for id_, person in zip(ids, people, strict=True)
            ],
            "region_nuts1": [person.get("region", "BE2") for person in people],
            "sex": [person.get("sex", "male") for person in people],
            "age": [person.get("age", 40) for person in people],
            "employment_income": pay,
            "has_belgian_job": [amount > 0 for amount in pay],
            "belgian_job_class": [value(person, "code", 1) for person in people],
            "us_work_class": [value(person, "code", 1) for person in people],
            "has_us_pay": [person.get("us_pay", True) for person in people],
            "has_us_nonfarm_profit": [
                person.get("nonfarm", 0) > 0 for person in people
            ],
            "has_us_farm_profit": [person.get("farm", 0) > 0 for person in people],
            "nonfarm_self_employment_income": [
                float(person.get("nonfarm", 0)) for person in people
            ],
            "farm_self_employment_income": [
                float(person.get("farm", 0)) for person in people
            ],
            CONTRIBUTIONS: [float(person.get("owed", 0)) for person in people],
            **{
                column: pd.array([person.get(name) for person in people], "Int64")
                for column, name in (
                    ("partner_person_id", "partner"),
                    ("parent_1_person_id", "parent"),
                    ("parent_2_person_id", "other_parent"),
                )
            },
        }
    )


def _household(people):
    table = _table(people)
    years = {
        home: person.get("year", 2024)
        for home, person in zip(table["person_household_id"], people, strict=True)
    }
    return pd.DataFrame(
        {
            "household_id": sorted(years),
            "source_household_id": [
                f'[["int","{years[home]}"],["int","{home}"]]' for home in sorted(years)
            ],
        }
    )


def _weights(people, name):
    return np.array([float(person.get(name, 1)) for person in people])


def _receipt(people, rates=None):
    """What be.jobs.choose would record of these people at their starting weights."""
    rates, table = rates or _rates(), _table(people)
    weights = pd.Series(_weights(people, "starting"))
    cells = []
    for region, sex, age in CELLS:
        name = f"{region.lower()}__{sex}__{age}"
        employees = np.mean(
            [
                rates[f"rsz_employees_by_residence_region_sex_age__{name}__2025q{q}"]
                for q in (1, 2, 3, 4)
            ]
        )
        rate = employees / rates[f"statbel_residents_by_region_sex_job_age__{name}"]
        inside = (
            (table["region_nuts1"] == region)
            & (table["sex"] == sex)
            & (table["age"] >= AGES[age])
            & (table["age"] < (AGES[age] + 5 if age != "70_plus" else 200))
        )
        job, codes = table["has_belgian_job"], table["belgian_job_class"]
        cells.append(
            {
                "cell": name,
                "rate": rate,
                "wanted": rate * weights[inside].sum(),
                "got": weights[inside & job].sum(),
                "classes": [
                    {
                        "class": code,
                        "available": weights[inside & (codes == code)].sum(),
                        "taken": weights[inside & (codes == code) & job].sum(),
                        "rows_taken": 0,
                    }
                    for code in range(1, 9)
                ],
            }
        )
    return {"mode": "ordered", "cells": cells}


def _given(people, controls=False, **changes):
    """The arguments of ``jobs_report`` for these people."""
    return {
        "person": _table(people),
        "household": _household(people),
        "starting": _weights(people, "starting"),
        "calibrated": _weights(people, "calibrated"),
        "rates": _rates(),
        "receipt": _receipt(people),
        "controls": {
            run: _table(people, run) for run in ("merged_classes", "random_in_cell")
        }
        if controls
        else None,
        "annual_factor": "224.1",
    } | changes


def _report(people, **changes):
    """Every figure, unless a test asks for the file that may be published."""
    given = {"internal": True} | _given(people, **changes)
    return report.jobs_report(given.pop("person"), given.pop("household"), **given)


def _main(result, mark):
    return result["marks"][mark]["runs"]["main"]


def _lines(result, mark):
    return {line["name"]: line for line in _main(result, mark)["lines"]}


def _missed(result, mark):
    lines = _lines(result, mark).values()
    return [line["name"] for line in lines if line["verdict"] == "miss"]


# ---------------------------------------------------------------------------
# The marks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("last", "wanted", "distance", "verdict"),
    [(250, 500, 250, "pass"), (240, 495, 255, "miss")],
)
def test_mark_a_allows_the_heaviest_persons_weight(last, wanted, distance, verdict):
    """Three of 250 have a job. The fourth has none and changes the number wanted."""
    people = [{"starting": 250, "pay": 20_000, "calibrated": 9}] * 3
    people += [{"starting": last, "calibrated": 7}]
    # Nobody under 15 is in a cell.
    people += [{"starting": 5_000, "age": 14}]
    result = _report(people)
    lines = _lines(result, "A")
    assert lines.pop("be2__male__40_44") == {
        "name": "be2__male__40_44",
        "model": 750,
        "published": wanted,
        "distance": distance,
        "limit": 250,
        "verdict": verdict,
    }
    # The other 71 cells hold nobody, so the mark can miss but it can't pass.
    assert len(lines) == 71
    assert {line["verdict"] for line in lines.values()} == {"not measured"}
    whole = {"pass": "not measured", "miss": "miss"}[verdict]
    assert _main(result, "A")["verdict"] == whole
    assert result["marks"]["A"]["weights"] == "starting"


def _country(**scales):
    """In each cell one person with a job and one without, who weigh 500 each.

    ``scales`` multiplies the calibrated weights of a region, a sex or an age band.
    """
    people = []
    for region, sex, age in CELLS:
        scale = np.prod([scales.get(name, 1) for name in (region, sex, f"a{age}")])
        shared = {"region": region, "sex": sex, "age": AGES[age], "starting": 500}
        shared["calibrated"] = 500 * scale * scales.get("all", 1)
        people += [{**shared, "pay": 20_000}, shared]
    return people


def test_counts_that_equal_the_published_ones_pass():
    """Each region, sex and age has its own size, so another's figure can't fit."""
    people, rates = [], _rates()
    for region, sex, age in CELLS:
        size = {"BE1": 100, "BE2": 200, "BE3": 300}[region]
        size += {"male": 10, "female": 20}[sex] + list(AGES).index(age)
        cell = f"{region.lower()}__{sex}__{age}"
        # No quarter equals the mean of the four.
        for quarter, more in enumerate((-60, -10, 30, 40), start=1):
            name = f"rsz_employees_by_residence_region_sex_age__{cell}__2025q{quarter}"
            rates[name] = size + more
        shared = {"region": region, "sex": sex, "age": AGES[age]}
        for weight, pay in ((size, 20_000), (1_000 - size, 0)):
            people += [{**shared, "pay": pay, "starting": weight, "calibrated": weight}]
    result = _report(people, rates=rates, receipt=_receipt(people, rates))
    for mark in "ABC":
        assert _main(result, mark)["verdict"] == "pass"
        distances = [line["distance"] for line in _main(result, mark)["lines"]]
        assert distances == pytest.approx([0] * len(distances), abs=1e-9)
    assert len(_lines(result, "A")) == 72
    found = {name: line["published"] for name, line in _lines(result, "B").items()}
    assert found == {
        "country": 15_876,
        **{"be1": 2_892, "be2": 5_292, "be3": 7_692},
        **{"male": 7_758, "female": 8_118},
    }
    found = {name: line["published"] for name, line in _lines(result, "C").items()}
    bands = {age: 1_290 + 6 * place for place, age in enumerate(AGES)}
    assert found == bands | {"65_and_over": 2_706}


@pytest.mark.parametrize("internal", [True, False])
def test_mark_a_names_a_cell_that_holds_nobody(internal):
    empty = {"region": "BE3", "sex": "female", "age": 65}
    people = [
        person
        for person in _country()
        if any(person[name] != value for name, value in empty.items())
    ]
    assert len(people) == 2 * 71
    result = _report(people, internal=internal)
    assert _main(result, "A")["verdict"] == "not measured"
    lines = _lines(result, "A")
    assert len(lines) == 72
    assert lines.pop("be3__female__65_69") == {
        "name": "be3__female__65_69",
        **dict.fromkeys(("model", "published", "distance", "limit")),
        "verdict": "not measured",
    }
    assert {line["verdict"] for line in lines.values()} == {"pass"}
    # The first class fills each cell that holds people, and only those.
    assert result["first_class"].startswith("In 71 of 72 cells")


@pytest.mark.parametrize(
    ("scales", "missed"),
    [
        ({"all": 1.0199}, []),
        ({"all": 1.0201}, ["country", "male", "female"]),
        ({"all": 0.9799}, ["country", "male", "female"]),
        ({"BE3": 1.0299}, []),
        ({"BE3": 1.0301}, ["be3"]),
        ({"male": 1.0199}, []),
        ({"male": 1.0201}, ["male"]),
    ],
)
def test_mark_b_holds_the_country_each_region_and_each_sex(scales, missed):
    result = _report(_country(**scales))
    assert _missed(result, "B") == missed
    assert _main(result, "B")["verdict"] == ("miss" if missed else "pass")
    # The starting weights didn't move, so mark A doesn't either.
    assert _main(result, "A")["verdict"] == "pass"


@pytest.mark.parametrize(
    ("scales", "missed"),
    [
        ({"a30_34": 1.0499}, []),
        ({"a30_34": 1.0501}, ["30_34"]),
        ({"a30_34": 0.9499}, ["30_34"]),
        ({"a70_plus": 1.0501}, ["70_plus"]),
        ({"a65_69": 1.06, "a70_plus": 1.0402}, ["65_69", "65_and_over"]),
    ],
)
def test_mark_c_holds_each_age_band_and_65_and_over(scales, missed):
    result = _report(_country(**scales))
    assert _missed(result, "C") == missed
    assert _main(result, "C")["verdict"] == ("miss" if missed else "pass")


def _last_resort(first, last, name, other=1):
    """People with a job in two cells. ``last`` is the weight of codes 5 to 8 in one."""
    return [
        {"pay": 20_000, name: first},
        {"pay": 20_000, name: last / 2, "code": 5, "us_pay": False},
        {"pay": 20_000, name: last / 2, "code": 8, "us_pay": False},
        {"pay": 20_000, name: other, "sex": "female"},
        # Codes without a job don't count.
        {name: 9_000, "code": 7, "us_pay": False},
    ]


@pytest.mark.parametrize("name", ["starting", "calibrated"])
@pytest.mark.parametrize(
    ("weights", "overall", "highest", "missed"),
    [
        # 100 of 1,000 in the cell, and of 9,000 overall.
        ((900, 100, 8_000), 100 / 90, 10, []),
        ((899, 101, 8_000), 101 / 90, 10.1, ["highest cell, be2__male__40_44"]),
        # 20 of 1,000, all in one cell but for a weight of zero.
        ((980, 20, 0), 2, 2, []),
        ((979, 21, 0), 2.1, 2.1, ["overall"]),
    ],
)
def test_mark_d_limits_the_last_resort_at_both_weights(
    name, weights, overall, highest, missed
):
    first, last, other = weights
    people = _last_resort(first, last, name, other)
    # At the other weights, nobody without US pay counts for much.
    usual = {"starting": "calibrated", "calibrated": "starting"}[name]
    for person in people:
        person[usual] = 1e-6 if person.get("code") else 1
    result = _report(people)
    lines = _lines(result, "D")
    assert lines[f"overall, {name} weights"]["model"] == pytest.approx(overall)
    line = lines[f"highest cell, be2__male__40_44, {name} weights"]
    assert line["model"] == pytest.approx(highest)
    assert _missed(result, "D") == [f"{line}, {name} weights" for line in missed]
    assert _main(result, "D")["verdict"] == ("miss" if missed else "pass")
    assert len(lines) == 4


@pytest.mark.parametrize("code", [4, 5, 6, 7, 8])
def test_the_last_resort_is_codes_5_to_8(code):
    people = [{"pay": 20_000, "calibrated": 970}]
    people += [{"pay": 20_000, "calibrated": 30, "code": code}]
    line = _lines(_report(people), "D")["overall, calibrated weights"]
    assert line["model"] == pytest.approx(3 if code > 4 else 0)
    assert line["verdict"] == ("miss" if code > 4 else "pass")


def test_marks_that_no_table_can_show_say_so():
    result = _report(_country())
    for mark in "EF":
        assert _main(result, mark) == {"verdict": "not measured", "lines": []}
    assert "until the unemployment and pension steps" in result["marks"]["E"]["note"]
    assert (
        "test_doubling_every_us_dollar_changes_nothing" in result["marks"]["F"]["note"]
    )


def _mother(home, id_, weight, *, works, partner=False, year=2024, **more):
    """A mother, whose own id is ``id_``, her child and perhaps her partner."""
    shared = {"home": home, "calibrated": weight, "year": year}
    people = [
        {**shared, "sex": "female", "age": 30, "farm": -10 if works else 0, **more},
        {**shared, "age": 17, "parent": id_},
    ]
    if partner:
        people[0]["partner"] = id_ + 2
        people += [{**shared, "partner": id_}]
    return people


def _mothers(lone_who_work):
    """1,000 lone mothers and 1,000 with a partner, of whom 815 work."""
    people = _mother(1, 1, lone_who_work, works=True, age=25)
    people += _mother(2, 3, 1_000 - lone_who_work, works=False)
    people += _mother(3, 5, 815, works=True, partner=True, age=49)
    people += _mother(4, 8, 185, works=False, partner=True)
    # None of these is a mother of 25 to 49 in a household of 2024 or 2025.
    people += _mother(5, 11, 9_000, works=False, year=2023)
    people += _mother(6, 13, 9_000, works=False, age=50)
    people += _mother(7, 15, 9_000, works=False, age=24)
    people += _mother(8, 17, 9_000, works=False, sex="male")
    grown = _mother(9, 19, 9_000, works=False)
    grown[1]["age"] = 18
    elsewhere = _mother(10, 21, 9_000, works=False)
    elsewhere[1]["home"] = 11
    return [*people, *grown, *elsewhere]


@pytest.mark.parametrize(
    ("lone", "gap", "verdict"),
    [
        (670, -14.5, "pass"),
        (601, -21.4, "pass"),
        (599, -21.6, "miss"),
        (739, -7.6, "pass"),
        (741, -7.4, "miss"),
    ],
)
def test_mark_g_compares_lone_and_partnered_mothers(lone, gap, verdict):
    """A farm loss is work too. The gap is within 7 points of -14.5, or it isn't."""
    result = _report(_mothers(lone))
    lines = _lines(result, "G")
    assert lines["lone"]["model"] == pytest.approx(lone / 10)
    assert lines["partnered"]["model"] == pytest.approx(81.5)
    assert lines["lone_less_partnered"]["model"] == pytest.approx(gap)
    assert lines["lone_less_partnered"]["published"] == 67.0 - 81.5 == -14.5
    assert _main(result, "G")["verdict"] == verdict
    # The two shares are printed without a verdict.
    assert lines["lone"]["verdict"] is lines["partnered"]["verdict"] is None


def test_a_household_of_2025_counts_and_a_second_parent_too():
    people = _mothers(670)
    for person in people[:2]:
        person["year"] = 2025
    people[1]["other_parent"] = people[1].pop("parent")
    assert _main(_report(people), "G")["verdict"] == "pass"


def test_without_a_lone_mother_the_gap_is_not_measured():
    result = _report(_mother(1, 1, 5, works=True, partner=True))
    line = _lines(result, "G")["lone_less_partnered"]
    assert (line["model"], line["distance"]) == (None, None)
    assert _main(result, "G")["verdict"] == "not measured"


def test_mark_h_has_no_limit():
    """108 of 1,000 people of 18 to 59 live where nobody works."""
    people = [
        {"home": 1, "calibrated": 100, "age": 18},
        {"home": 1, "calibrated": 8, "age": 59},
        # Neither of these is 18 to 59.
        {"home": 1, "calibrated": 70, "age": 60},
        {"home": 1, "calibrated": 70, "age": 17},
        # Somebody of 62 works in this home, and somebody has a loss in that one.
        {"home": 2, "calibrated": 892 / 2, "age": 30},
        {"home": 2, "calibrated": 40, "age": 62, "pay": 100},
        {"home": 3, "calibrated": 892 / 2, "age": 30, "nonfarm": -1},
    ]
    result = _report(people)
    line = _lines(result, "H")["18_to_59"]
    assert line["model"] == pytest.approx(10.8)
    assert (line["published"], line["limit"], line["verdict"]) == (10.8, None, None)
    assert _main(result, "H")["verdict"] is None
    assert "narrower than the survey's" in result["marks"]["H"]["note"]


def _paid(high, low, name="calibrated", **shared):
    """Two people with a job, at EUR 200 a day and a cent a year below it."""
    return [{"pay": HIGH, name: high, **shared}, {"pay": LOW, name: low, **shared}]


@pytest.mark.parametrize(
    ("men", "women", "missed"),
    [
        (347, 341, []),
        (396, 292, []),
        (398, 341, ["male"]),
        (347, 290, ["female"]),
    ],
)
def test_mark_i_compares_high_pay_by_sex(men, women, missed):
    people = _paid(men, 1_000 - men) + _paid(women, 1_000 - women, sex="female")
    # Nobody without a job counts.
    result = _report([*people, {"calibrated": 5_000}])
    lines = _lines(result, "I")
    assert lines["male"]["model"] == pytest.approx(men / 10)
    assert lines["female"]["model"] == pytest.approx(women / 10)
    assert _missed(result, "I") == missed
    assert _main(result, "I")["verdict"] == ("miss" if missed else "pass")


@pytest.mark.parametrize(("factor", "share"), [("224.1", 30), ("224.2", 0), (224, 100)])
def test_high_pay_follows_the_annual_factor(factor, share):
    """EUR 44,820 is 200 a day over 224.1 days, and over no other number of days."""
    line = _lines(_report(_paid(300, 700), annual_factor=factor), "I")["male"]
    assert line["model"] == pytest.approx(share)


def _by_age(young, middle, old):
    """1,000 people with a job in each age group, paid by which end they are at."""
    people = []
    for high, ages in ((young, (15, 29)), (middle, (30, 49)), (old, (50, 64))):
        first, last = ages
        people += [
            {"pay": HIGH, "calibrated": high, "age": first},
            {"pay": LOW, "calibrated": 1_000 - high, "age": last},
        ]
    return people + _paid(9_000, 0, age=65)


@pytest.mark.parametrize(
    ("shares", "missed"),
    [
        ((83, 365, 479), []),
        ((132, 316, 528), []),
        ((134, 365, 479), ["under_30"]),
        ((83, 314, 479), ["30_to_49"]),
        ((83, 365, 530), ["50_to_64"]),
    ],
)
def test_mark_j_compares_high_pay_by_age(shares, missed):
    result = _report(_by_age(*shares))
    lines = _lines(result, "J")
    assert [line["model"] for line in lines.values()] == [
        pytest.approx(share / 10) for share in shares
    ]
    assert _missed(result, "J") == missed
    assert _main(result, "J")["verdict"] == ("miss" if missed else "pass")


def test_the_published_shares_of_high_pay_are_table_17s():
    """Recomputed from Belgium's own facts, which the pay map reads too."""
    with gzip.open(T17, "rt", encoding="utf-8") as lines:
        facts = [json.loads(line) for line in lines]

    def share(name, labels):
        rows = [
            (fact["dimensions"]["rsz.daily_wage_class"], fact["value"])
            for fact in facts
            if fact["period"]["value"] == "2025-Q1"
            and fact["dimensions"][name] in labels
            and fact["dimensions"]["rsz.daily_wage_class"] != "Onbekend-Inconnu"
        ]
        high = sum(count for label, count in rows if label in ("200 - 299", ">= 300"))
        return 100 * high / sum(count for _, count in rows)

    age = "rsz.age_class"
    for mark, name, found in (
        ("I", "male", share("rsz.sex", ["Man-Homme"])),
        ("I", "female", share("rsz.sex", ["Vrouw-Femme"])),
        ("J", "under_30", share(age, ["-20", "20-24", "25-29"])),
        ("J", "30_to_49", share(age, ["30-34", "35-39", "40-44", "45-49"])),
        ("J", "50_to_64", share(age, ["50-54", "55-59", "60-64"])),
    ):
        assert report.PUBLISHED[mark][name][0] == pytest.approx(found, abs=0.0501)


# ---------------------------------------------------------------------------
# Weights and runs
# ---------------------------------------------------------------------------


def _two_weights(good, bad):
    """People who fit G, I and J at their ``good`` weights and none at their ``bad``."""
    people = _mothers(670)
    for person in people:
        person[good] = person.pop("calibrated")
        person[bad] = person[good]
    # At bad weights 30% of lone mothers work, not 67%.
    for person, weight in zip(people[:4], (300, 300, 700, 700), strict=True):
        person[bad] = weight
    # At bad weights each pair trades its weights, so high pay becomes the rule.
    for sex, (age, high) in product(
        ("male", "female"), ((25, 0.083), (40, 0.365), (55, 0.479))
    ):
        size = 200 if age == 25 else 400
        weights = high * size, (1 - high) * size
        for pay, one, other in zip((HIGH, LOW), weights, weights[::-1], strict=True):
            people.append({"sex": sex, "age": age, "pay": pay, good: one, bad: other})
    return people


@pytest.mark.parametrize(
    ("good", "bad", "verdict"),
    [("calibrated", "starting", "pass"), ("starting", "calibrated", "miss")],
)
def test_the_marks_read_calibrated_weights(good, bad, verdict):
    result = _report(_two_weights(good, bad))
    for mark in "GIJ":
        assert _main(result, mark)["verdict"] == verdict
        # The starting weights are printed beside them, without a verdict.
        before = _main(result, mark)["at_starting_weights"]
        lines = _lines(result, mark)
        assert before.keys() == lines.keys()
        assert "verdict" not in before
        limited = [name for name, line in lines.items() if line["limit"]]
        far = max(abs(before[name] - lines[name]["published"]) for name in limited)
        assert (far > lines[limited[0]]["limit"]) == (verdict == "pass")
    assert set(_main(result, "H")) == {"verdict", "lines", "at_starting_weights"}
    for mark in "ABCDEF":
        assert "at_starting_weights" not in _main(result, mark)


#: Which runs give a job, or high pay, to the person who tells the runs apart.
ALL = ("main", "merged_classes", "random_in_cell")


def _three_runs(**others):
    """People whom the main run fits exactly on G and J, and closely on I.

    ``others`` gives, for each mark, the runs in which one more person works or has
    high pay. That moves the mark by 5.5 points in G and by 5 or more in I and J.
    """

    def pay(mark, amount, usual):
        return {run: amount if run in others.get(mark, ()) else usual for run in ALL}

    people = _mothers(670)
    # 55 of the thousand lone mothers may get a job, at low pay.
    people[2]["calibrated"] -= 55
    people += _mother(12, len(people) + 1, 55, works=False)
    people[-2]["pay"] = pay("G", LOW, 0)
    for sex, (age, high) in product(
        ("male", "female"), ((25, 83), (40, 365), (55, 479))
    ):
        shared = {"sex": sex, "age": age}
        people += _paid(high * 10, (1_000 - high) * 10 - 2_000, **shared)
        moved = pay("J", HIGH, LOW) if sex == "male" else LOW
        if sex == "female":
            moved = pay("I", HIGH, LOW)
        people += [{**shared, "pay": moved, "calibrated": 2_000}]
    return people


def test_the_rule_must_be_closer_than_the_random_run():
    chance = ("random_in_cell",)

    def against(**others):
        result = _report(_three_runs(**others), controls=True)["against_random"]
        return result["verdict"], {
            mark: line["verdict"] for mark, line in result["marks"].items()
        }

    # Closer on all three: only the random run gives those people more.
    everything = {"G": chance, "I": chance, "J": chance}
    assert against(**everything) == ("pass", dict.fromkeys("GIJ", "pass"))
    # Farther on one: the main run strays in G, and the random run doesn't.
    verdict, marks = against(**{**everything, "G": ("main",)})
    assert (verdict, marks) == ("miss", {"G": "miss", "I": "pass", "J": "pass"})
    # Equal on one: both runs stray by the same distance.
    verdict, marks = against(**{**everything, "G": ("main", "random_in_cell")})
    assert (verdict, marks) == ("miss", {"G": "miss", "I": "pass", "J": "pass"})
    # Equal on all, at no distance at all, is a miss too.
    assert against() == ("miss", dict.fromkeys("GIJ", "miss"))


def test_the_comparison_with_chance_takes_the_largest_distance():
    def line(distance, limit=5):
        return {"distance": distance, "limit": limit}

    def verdicts(main, chance):
        runs = {
            run: {
                "G": {"lines": [line(gap[0]), line(99, None)]},
                "I": {"lines": [line(distance) for distance in gap]},
                "J": {"lines": [line(distance) for distance in gap]},
            }
            for run, gap in (("main", main), ("random_in_cell", chance))
        }
        found = report._against_random(runs)
        return found["verdict"], found["marks"]["I"]

    assert verdicts((1, 4), (2, 5)) == (
        "pass",
        {"main": 4, "random_in_cell": 5, "verdict": "pass"},
    )
    # Closer on two of three groups, but not in its largest distance.
    assert verdicts((1, 1, 6), (2, 5, 5))[1]["verdict"] == "miss"
    assert verdicts((1, None), (2, 5))[0] == "not measured"


def test_the_report_says_when_the_order_adds_nothing():
    merged, chance = ("merged_classes",), ("random_in_cell",)
    same = _report(_three_runs(G=chance, I=chance, J=chance), controls=True)["order"]
    assert same["largest_difference"] == 0
    assert "the order adds nothing we can measure" in same["note"]
    other = _report(_three_runs(G=merged), controls=True)["order"]
    assert other["largest_difference"] == pytest.approx(5.5)
    assert other["note"] is None
    for gap, note in ((0.09, report.SAME_ORDER), (0.11, None)):
        lines = [{"model": 30.0, "limit": 5}, {"model": 70.0, "limit": None}]
        moved = [{"model": 30.0 - gap, "limit": 5}, {"model": 0.0, "limit": None}]
        runs = {
            "main": {mark: {"lines": lines} for mark in "GIJ"},
            "merged_classes": {mark: {"lines": moved} for mark in "GIJ"},
        }
        assert report._order(runs)["note"] == note


def test_the_control_runs_stand_beside_the_main_run():
    people = _three_runs(G=("random_in_cell",))
    result = _report(people, controls=True)
    assert result["marks"].keys() == set("ABCDEFGHIJ")
    for mark in result["marks"].values():
        assert list(mark["runs"]) == list(ALL)
    # Everybody who may have a job has code 1 there.
    last = {
        run: marks["verdict"] for run, marks in result["marks"]["D"]["runs"].items()
    }
    assert last == {
        "main": "pass",
        "merged_classes": "pass",
        "random_in_cell": "not measured",
    }
    # Only the random run gives a job to one more woman of 30, who weighs 1 and then 55.
    for mark, names, weight in (
        ("A", ["be2__female__30_34"], 1),
        ("B", ["country", "be2", "female"], 55),
        ("C", ["30_34"], 55),
    ):
        main, merged, random = (
            {line["name"]: line["model"] for line in marks["lines"]}
            for marks in result["marks"][mark]["runs"].values()
        )
        assert merged == main
        assert random == main | {name: main[name] + weight for name in names}
    alone = _report(people)
    assert list(alone["marks"]["B"]["runs"]) == ["main"]
    assert alone["against_random"] is alone["order"] is None
    for mark, found in alone["marks"].items():
        assert found["runs"]["main"] == result["marks"][mark]["runs"]["main"]


def test_the_report_names_the_weights_used_with_unemployment_on():
    given = _given(_three_runs(G=("random_in_cell",)), controls=True)
    for table in (given["person"], *given["controls"].values()):
        table["receives_unemployment_benefit"] = False
    result = report.jobs_report(**given)
    text = " ".join(result["limits_of_the_count"])
    assert "the main run's starting and calibrated weights for both controls" in text
    assert "the controls' own calibrated weights can differ" in text


# ---------------------------------------------------------------------------
# What the report always says
# ---------------------------------------------------------------------------


def test_the_report_counts_the_cells_that_the_first_class_fills():
    """Two cells hold people. In one, code 1 weighs as much as the number wanted."""
    people = [
        {"starting": 500, "pay": 20_000},
        {"starting": 500, "code": 2},
        {"starting": 499, "sex": "female", "pay": 20_000},
        {"starting": 501, "sex": "female", "code": 3},
    ]
    result = _report(people)
    alone = [
        {"starting": 500, "pay": 20_000, "code": 2},
        {"starting": 500, "code": 3},
    ]
    # Class 2 fills this cell, so class 1 alone doesn't.
    assert _report(alone)["first_class"].startswith("In 0 of 72 cells")
    # The other 70 cells hold nobody, so nobody fills them.
    assert result["first_class"] == (
        "In 1 of 72 cells the first class alone fills the cell. There the US answers "
        "decide little: a random number chooses among people who all had a job at the "
        "US interview."
    )
    assert result["aimed_at"] == (
        "The counts match because the draw aims at them. That is not evidence for the "
        "rule."
    )
    cells = {row["cell"]: row for row in result["cells"]}
    assert len(cells) == 72
    cell = cells["be2__female__40_44"]
    assert (cell["rate"], cell["wanted"], cell["got"]) == (0.5, 500, 499)
    assert cell["classes"][:3] == [
        {"class": 1, "available": 499, "taken": 499},
        {"class": 2, "available": 0, "taken": 0},
        {"class": 3, "available": 501, "taken": 0},
    ]
    assert len(cell["classes"]) == 8
    text = " ".join(result["limits_of_the_count"])
    for words in ("across the border", "international bodies", "student contract"):
        assert words in text
    assert "unknown address" in text and "1 January 2025" in text


def test_the_groups_that_no_mark_shows():
    people = [
        # US pay and no job: four people, two of them with a profit.
        {"calibrated": 2},
        {"calibrated": 23, "farm": 1},
        {"calibrated": 3, "nonfarm": 900, "owed": 500},
        {"calibrated": 5, "farm": -20},
        # Contributions above all they earn: 700 of 600, and not 700 of 700.
        {"calibrated": 7, "pay": 500, "nonfarm": 100, "owed": 700, "region": "BE1"},
        {"calibrated": 11, "pay": 500, "farm": 200, "owed": 700, "region": "BE1"},
        # A loss and no US pay: the second is barred, and the last isn't.
        {"calibrated": 13, "us_pay": False, "nonfarm": -1, "code": 6, "pay": 1_000},
        {"calibrated": 17, "us_pay": False, "farm": -1, "code": 9},
        {"calibrated": 19, "us_pay": False, "code": 5},
        {"calibrated": 29, "us_pay": False, "farm": -1, "code": 6},
    ]
    groups = _report(people)["groups"]
    lost = groups["us_pay_without_a_belgian_job"]
    assert (lost["people"], lost["with_self_employment_profit"]) == (33, 26)
    assert "treat that profit as their main activity" in lost["note"]
    above = groups["contributions_above_earnings"]
    assert (above["people"], above["contributions"]) == (7, 7 * 700)
    assert "can't be read without this" in above["note"]
    assert groups["loss_and_not_barred"]["people"] == 13 + 29
    pay = groups["pay"]
    assert pay["label"] == "compared, never fitted"
    assert pay["mean_by_region"] == {"BE1": 500, "BE2": 1_000, "BE3": None}
    assert pay["total"] == 18 * 500 + 13 * 1_000


# ---------------------------------------------------------------------------
# Small groups
# ---------------------------------------------------------------------------

HIDDEN = "withheld"


def _verdicts(result):
    """Every verdict in the report, in order."""
    found = []

    def walk(item):
        if isinstance(item, dict):
            found.extend(value for key, value in item.items() if key == "verdict")
        for value in item.values() if isinstance(item, dict) else item:
            if isinstance(value, dict | list):
                walk(value)

    walk(result)
    return found


@pytest.mark.parametrize(("count", "shown"), [(999, False), (1_000, True)])
def test_figures_for_fewer_than_1000_surveyed_people_are_withheld(count, shown):
    """The weights add up to far more than 1,000 either way: only rows count."""
    people = [{"pay": LOW, "starting": 5, "calibrated": 7, "owed": 50_000}] * count
    full, result = _report(people), _report(people, internal=False)

    def check(find, value):
        assert find(full) == pytest.approx(value)
        assert find(result) == (find(full) if shown else HIDDEN)

    cell = "be2__male__40_44"
    place = [row["cell"] for row in full["cells"]].index(cell)
    for key, value in (
        ("model", 5 * count),
        ("published", 2.5 * count),
        ("distance", 2.5 * count),
    ):
        check(lambda found, key=key: _lines(found, "A")[cell][key], value)
    for mark, name in (
        *(("B", name) for name in ("country", "be2", "male")),
        ("C", "40_44"),
    ):
        check(
            lambda found, at=(mark, name): _lines(found, at[0])[at[1]]["model"],
            7 * count,
        )
        line = _lines(result, mark)[name]
        assert (line["distance"] == HIDDEN) != shown
        assert line["published"] > 0 and line["limit"] > 0
    for name in ("overall, starting weights", "overall, calibrated weights"):
        check(lambda found, name=name: _lines(found, "D")[name]["model"], 0)
    for mark, name in (("H", "18_to_59"), ("I", "male"), ("J", "30_to_49")):
        check(lambda found, at=(mark, name): _lines(found, at[0])[at[1]]["model"], 0)
        check(
            lambda found, at=(mark, name): _main(found, at[0])["at_starting_weights"][
                at[1]
            ],
            0,
        )
    check(lambda found: found["cells"][place]["wanted"], 2.5 * count)
    check(lambda found: found["cells"][place]["got"], 5 * count)
    for key in ("available", "taken"):
        check(
            lambda found, key=key: found["cells"][place]["classes"][0][key], 5 * count
        )
    check(lambda found: found["groups"]["pay"]["total"], 7 * count * LOW)
    check(lambda found: found["groups"]["pay"]["mean_by_region"]["BE2"], LOW)
    above = "contributions_above_earnings"
    check(lambda found: found["groups"][above]["people"], 7 * count)
    check(lambda found: found["groups"][above]["contributions"], 7 * count * 50_000)
    # The heaviest person is one person. Groups that hold nobody aren't small.
    assert _lines(full, "A")[cell]["limit"] == 5
    assert _lines(result, "A")[cell]["limit"] == HIDDEN
    assert _lines(result, "B")["be1"]["model"] == 0
    assert result["groups"]["loss_and_not_barred"]["people"] == 0
    assert result["cells"][0] == full["cells"][0]
    # The published rate and every verdict stay.
    assert result["cells"][place]["rate"] == 0.5
    assert _verdicts(result) == _verdicts(full)
    assert "miss" in _verdicts(result)


@pytest.fixture
def small_is_under_10(monkeypatch):
    """The same rule with a lower limit, so the tables stay short."""
    monkeypatch.setattr(report, "SMALLEST_GROUP", 10)


def _shown(result, mark):
    return [
        name for name, line in _lines(result, mark).items() if line["model"] != HIDDEN
    ]


@pytest.mark.parametrize(
    ("sizes", "shown"),
    [
        ((10, 10, 10), ["country", "be1", "be2", "be3"]),
        # The country less BE1 and BE2 is BE3, so BE2 goes too.
        ((20, 15, 9), ["country", "be1"]),
        # The country less BE1 is six people of BE2 and BE3 together.
        ((20, 3, 3), ["country"]),
        # Ten people of BE2 and BE3 together aren't a small group.
        ((20, 5, 5), ["country", "be1"]),
    ],
)
@pytest.mark.usefixtures("small_is_under_10")
def test_a_subtraction_cannot_give_a_withheld_region_back(sizes, shown):
    people = [
        {"region": region, "pay": 20_000}
        for region, size in zip(("BE1", "BE2", "BE3"), sizes, strict=True)
        for _ in range(size)
    ]
    result = _report(people, internal=False)
    assert _shown(result, "B") == [*shown, "male", "female"]
    regions = [name.upper() for name in shown[1:]]
    pay = result["groups"]["pay"]
    assert pay["total"] == 20_000 * sum(sizes)
    means = pay["mean_by_region"].items()
    assert [name for name, mean in means if mean != HIDDEN] == regions


@pytest.mark.usefixtures("small_is_under_10")
def test_a_subtraction_cannot_give_a_withheld_age_band_back():
    """65 and over is the sum of two bands, and the country is the sum of all."""

    def shown(young, middle, old, oldest):
        sizes = {20: young, 40: middle, 65: old, 70: oldest}
        people = [
            {"age": age, "pay": 20_000}
            for age, size in sizes.items()
            for _ in range(size)
        ]
        found = _shown(_report(people, internal=False), "C")
        held = ("20_24", "40_44", "65_69", "70_plus", "65_and_over")
        return [name for name in held if name in found]

    assert shown(20, 20, 12, 9) == ["20_24", "40_44", "65_and_over"]
    # Six people are 65 and over: the country less both other bands.
    assert shown(20, 20, 3, 3) == ["20_24"]


@pytest.mark.usefixtures("small_is_under_10")
def test_a_subtraction_cannot_give_a_withheld_class_back():
    def cell(*sizes):
        """For each class, how many people have a job and how many have none."""
        people = [
            {"code": code, "pay": pay}
            for code, taken, left in sizes
            for pay, size in ((20_000, taken), (0, left))
            for _ in range(size)
        ]
        result = _report(people, internal=False)
        row = next(row for row in result["cells"] if row["cell"] == "be2__male__40_44")
        shown = {
            item["class"]: (item["available"], item["taken"])
            for item in row["classes"]
            if item["available"]
        }
        return row["wanted"], row["got"], shown

    # Four people of class 2 have a job. Class 1 is taken whole, so its size gives
    # them, and the size of class 2 gives the size of class 1.
    both = (HIDDEN, HIDDEN)
    assert cell((1, 30, 0), (2, 4, 40)) == (37, 34, {1: both, 2: both})
    # Four people of class 2 are left without a job.
    assert cell((1, 30, 0), (2, 40, 4), (3, 0, 40)) == (
        57,
        70,
        {1: (30, 30), 2: (HIDDEN, 40), 3: (HIDDEN, 0)},
    )
    # Four people of the cell have no job.
    assert cell((1, 30, 4)) == (17, HIDDEN, {1: (34, HIDDEN)})
    # Four people are barred.
    assert cell((1, 30, 20), (9, 0, 4)) == (27, 30, {1: (HIDDEN, 30)})


@pytest.mark.usefixtures("small_is_under_10")
def test_a_linked_percentage_is_withheld():
    def mothers(lone, lone_idle, paired, paired_idle):
        people = []
        for size, works, partner in (
            (lone, True, False),
            (lone_idle, False, False),
            (paired, True, True),
            (paired_idle, False, True),
        ):
            for _ in range(size):
                id_ = len(people) + 1
                people += _mother(id_, id_, 1, works=works, partner=partner)
        return _shown(_report(people, internal=False), "G")

    assert mothers(10, 10, 10, 10) == ["lone_less_partnered", "lone", "partnered"]
    # The gap and one percentage would give the other.
    assert mothers(10, 9, 10, 10) == ["partnered"]
    assert mothers(10, 10, 9, 10) == ["lone"]


@pytest.mark.usefixtures("small_is_under_10")
def test_high_pay_at_65_and_over_does_not_follow_from_the_other_ages():
    def shown(old):
        people = [
            {"age": age, "sex": sex, "pay": pay}
            for age, sex, pay in product((25, 40, 55), ("male", "female"), (HIGH, LOW))
            for _ in range(10)
        ]
        people += [{"age": 65, "pay": HIGH}] * old + [{"age": 65, "pay": LOW}] * 10
        result = _report(people, internal=False)
        return len(_shown(result, "I")), len(_shown(result, "J"))

    assert shown(10) == (2, 3)
    assert shown(9) == (2, 2)


@pytest.mark.usefixtures("small_is_under_10")
def test_a_comparison_of_runs_is_withheld_with_its_lines():
    chance = ("random_in_cell",)
    people = _three_runs(G=chance, I=chance, J=chance)
    full = _report(people, controls=True)
    result = _report(people, controls=True, internal=False)
    for mark, line in result["against_random"]["marks"].items():
        verdict = full["against_random"]["marks"][mark]["verdict"]
        assert line == {"main": HIDDEN, "random_in_cell": HIDDEN, "verdict": verdict}
    assert full["order"]["note"] == report.SAME_ORDER
    order = result["order"]
    assert order["largest_difference"] == order["note"] == HIDDEN
    assert _verdicts(result) == _verdicts(full)
    # Ten of each are enough to show all of it.
    crowd = [person for person in people if "home" not in person] * 10
    full = _report(crowd, controls=True)
    result = _report(crowd, controls=True, internal=False)
    for mark in "IJ":
        line = result["against_random"]["marks"][mark]
        assert line == full["against_random"]["marks"][mark]


def test_a_small_table_leaves_no_figure_of_its_own():
    """Other weights change the internal report. The public one stays the same."""
    chance = ("random_in_cell",)
    people = _three_runs(G=chance, I=chance, J=("merged_classes", *chance))
    code = {"main": 6, "merged_classes": 6, "random_in_cell": 1}
    # The first had US pay and a profit, and gets no job. The second has a loss, gets a
    # job and owes more than it pays. At these ages, no cell sits on mark A's limit.
    people += [
        {"sex": "female", "age": 25, "nonfarm": 900},
        {"age": 35, "pay": 500, "us_pay": False, "farm": -1, "code": code, "owed": 700},
    ]
    others = [
        person
        | {
            name: person.get(name, 1) * (1 + place / 100_000)
            for name in ("starting", "calibrated")
        }
        for place, person in enumerate(people)
    ]
    full, other = (_report(table, controls=True) for table in (people, others))
    for name in ("cells", "groups", "order", "against_random"):
        assert full[name] != other[name]
    for mark in "ABCDGHIJ":
        for run, marks in full["marks"][mark]["runs"].items():
            if (mark, run) != ("D", "random_in_cell"):
                assert marks != other["marks"][mark]["runs"][run]
    public, same = (
        _report(table, controls=True, internal=False) for table in (people, others)
    )
    assert public == same


@pytest.mark.usefixtures("small_is_under_10")
@pytest.mark.parametrize(("rest", "shown"), [(10, 15), (9, HIDDEN), (0, 15)])
def test_people_who_lose_us_pay_cannot_be_found_by_subtraction(rest, shown):
    """All of them less those with a profit leaves those without one.

    Mark H would count those too, if they were under 60.
    """
    people = [{"nonfarm": 900}] * 15 + [{"age": 62}] * rest
    lost = _report(people, internal=False)["groups"]["us_pay_without_a_belgian_job"]
    assert lost["people"] == 15 + rest
    assert lost["with_self_employment_profit"] == shown


@pytest.mark.usefixtures("small_is_under_10")
def test_mark_ds_highest_cell_counts_only_its_own_people():
    """Nine people of 30 have a job and no US pay, and 19 in the whole table."""
    people = [
        {"pay": 20_000, "age": age, "code": code}
        for age, code, size in ((40, 1, 40), (40, 5, 10), (30, 1, 10), (30, 5, 9))
        for _ in range(size)
    ]
    result = _report(people, internal=False)
    assert list(_lines(result, "D")) == [
        name
        for weights in ("starting", "calibrated")
        for name in (
            f"overall, {weights} weights",
            f"highest cell, be2__male__30_34, {weights} weights",
        )
    ]
    assert _shown(result, "D") == list(_lines(result, "D"))[::2]


def test_the_limit_is_one_number():
    assert report.SMALLEST_GROUP == 1_000


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def _set(name, column, value, row=0):
    """Change one cell of the main table, or of a control's."""

    def change(given):
        table = given["person"] if name == "main" else given["controls"][name]
        table.loc[table.index[row], column] = value

    return change


def _drop_the_flag(given):
    del given["person"]["has_belgian_job"]


def _reorder_a_control(given):
    table = given["controls"]["merged_classes"]
    given["controls"]["merged_classes"] = table.iloc[::-1].reset_index(drop=True)


def _lose_a_person_in_a_control(given):
    given["controls"]["random_in_cell"] = given["controls"]["random_in_cell"].iloc[1:]


def _give_one_control(given):
    del given["controls"]["random_in_cell"]


def _pass_the_main_table_as_merged(given):
    given["controls"]["merged_classes"] = given["person"].copy()


def _swap_the_controls(given):
    controls = given["controls"]
    controls["merged_classes"], controls["random_in_cell"] = (
        controls["random_in_cell"],
        controls["merged_classes"],
    )


def _one_weight_less(given):
    given["starting"] = given["starting"][1:]


def _a_missing_weight(given):
    given["calibrated"][3] = np.nan


def _two_weights_each(given):
    given["calibrated"] = np.column_stack([given["calibrated"]] * 2)


def _one_weight_more(given):
    given["calibrated"] = np.append(given["calibrated"], 1.0)


def _a_missing_rate(given):
    given["rates"].popitem()


def _another_rate(given):
    name = "statbel_residents_by_region_sex_job_age__be1__male__20_24"
    given["rates"][name] += 1


def _cells_in_another_order(given):
    given["receipt"]["cells"].reverse()


def _a_receipt_of_another_run(given):
    given["receipt"]["cells"][0]["got"] += 1


def _the_wrong_weights_first(given):
    given["starting"], given["calibrated"] = given["calibrated"], given["starting"]


def _a_household_less(given):
    given["household"] = given["household"].iloc[1:]


def _a_household_twice(given):
    given["household"] = pd.concat([given["household"], given["household"].iloc[:1]])


def _everybody_twice(given):
    for table in (given["person"], *given["controls"].values()):
        table["person_id"] = 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_drop_the_flag, "The main table has no has_belgian_job"),
        (_set("main", "employment_income", 0.0), "1 people have a Belgian job without"),
        (_set("main", "employment_income", 5.0, 1), "1 people have pay without a Bel"),
        (
            _set("random_in_cell", "employment_income", 0.0),
            "In the random_in_cell table, 1 people have a Belgian job without pay",
        ),
        (_set("main", "sex", "x"), "unknown region or sex"),
        (_reorder_a_control, "The merged_classes table holds other people or another"),
        (_lose_a_person_in_a_control, "random_in_cell table holds other people or"),
        (_give_one_control, "must be both merged_classes and random_in_cell, or None"),
        (_pass_the_main_table_as_merged, "merged_classes table has codes 2 to 4"),
        *(
            (_set(run, "belgian_job_class", code), f"The {run} table has codes 2 to 4")
            for run in ("merged_classes", "random_in_cell")
            for code in (2, 3, 4)
        ),
        (_swap_the_controls, "Are the two controls swapped"),
        (_one_weight_less, "The starting weights must hold one number per person"),
        (_one_weight_more, "The calibrated weights must hold one number per person"),
        (_two_weights_each, "The calibrated weights must hold one number per person"),
        (_a_missing_weight, "The calibrated weights holds a value that isn't finite"),
        (_everybody_twice, "holds somebody twice"),
        (_a_missing_rate, "The rates lack .*be3__female__70_plus"),
        (_another_rate, "The receipt's rate doesn't fit"),
        (_cells_in_another_order, "72 cells, in order"),
        (_a_receipt_of_another_run, "The receipt's got doesn't fit"),
        (_the_wrong_weights_first, "The receipt's got doesn't fit"),
        (_a_household_less, "must hold each person's household once"),
        (_a_household_twice, "must hold each person's household once"),
    ],
)
def test_the_report_refuses(change, message):
    people = _country(all=1.01)
    # The last resort shows which control is which.
    people[2]["code"] = {"main": 5, "merged_classes": 5, "random_in_cell": 1}
    people[4]["code"] = {"main": 2, "merged_classes": 1, "random_in_cell": 1}
    given = _given(people, controls=True)
    report.jobs_report(**given)
    change(given)
    with pytest.raises(ValueError, match=message):
        report.jobs_report(**given)


# ---------------------------------------------------------------------------
# The command, and the income report's caveat
# ---------------------------------------------------------------------------


def _files(folder, given):
    """The files that the command reads, and its arguments."""
    ids = given["person"]["person_id"]
    weights = pd.DataFrame(
        {
            "person_id": ids,
            "starting": given["starting"],
            "calibrated": given["calibrated"],
        }
    )
    tables = {
        "person": given["person"],
        "household": given["household"],
        # The weights' own order doesn't matter.
        "weights": weights.iloc[::-1],
        "merged-classes": given["controls"]["merged_classes"],
        "random-in-cell": given["controls"]["random_in_cell"],
    }
    documents = {
        "rates": given["rates"],
        "receipt": given["receipt"],
        "earnings-bands": {"annual_factor": given["annual_factor"]},
    }
    arguments = []
    for name, table in tables.items():
        table.to_parquet(folder / f"{name}.parquet")
        arguments += [f"--{name}", str(folder / f"{name}.parquet")]
    for name, document in documents.items():
        (folder / f"{name}.json").write_text(json.dumps(document))
        arguments += [f"--{name}", str(folder / f"{name}.json")]
    return arguments


def test_the_command_writes_one_new_file(monkeypatch, tmp_path, capsys):
    given = _given(_three_runs(G=("random_in_cell",)), controls=True)
    arguments, out = _files(tmp_path, given), tmp_path / "report.json"
    before = set(tmp_path.iterdir())
    report.main([*arguments, "--out", str(out)])
    assert set(tmp_path.iterdir()) - before == {out}
    expected = report.jobs_report(**given)
    assert json.loads(out.read_text()) == json.loads(json.dumps(expected))
    assert HIDDEN in out.read_text() and report.INTERNAL_NOTICE not in out.read_text()

    # Only the option writes everything, and the file then says so first.
    everything = tmp_path / "internal.json"
    report.main([*arguments, "--internal", "--out", str(everything)])
    expected = report.jobs_report(**given, internal=True)
    text = everything.read_text()
    assert json.loads(text) == json.loads(json.dumps(expected))
    assert next(iter(json.loads(text).values())) == "Internal: not for publication"
    assert text.startswith('{\n  "notice": "Internal: not for publication"')
    assert f'"{HIDDEN}"' not in text

    made = out.read_bytes()
    with pytest.raises(SystemExit):
        report.main([*arguments, "--out", str(out)])
    assert "exists already" in capsys.readouterr().err
    assert out.read_bytes() == made

    # A file that appears while the report is made is kept too.
    late = tmp_path / "late.json"

    def slow(*tables, **values):
        late.write_text("somebody else's")
        return {}

    with monkeypatch.context() as patch:
        patch.setattr(report, "jobs_report", slow)
        with pytest.raises(FileExistsError):
            report.main([*arguments, "--out", str(late)])
    assert late.read_text() == "somebody else's"

    # Without both controls, or with one, the command compares or stops.
    other = tmp_path / "other.json"
    place = arguments.index("--random-in-cell")
    one = arguments[:place] + arguments[place + 2 :]
    with pytest.raises(SystemExit):
        report.main([*one, "--out", str(other)])
    assert "both control runs or neither" in capsys.readouterr().err
    assert not other.exists()
    place = one.index("--merged-classes")
    report.main([*one[:place], *one[place + 2 :], "--out", str(other)])
    assert json.loads(other.read_text())["against_random"] is None


def test_each_person_needs_one_weight():
    person = pd.DataFrame({"person_id": [3, 1, 2]})
    weights = pd.DataFrame(
        {"person_id": [1, 2, 3], "starting": [1.0, 2, 3], "calibrated": [4.0, 5, 6]}
    )
    found = report.weights_in_order(person, weights)
    assert [values.tolist() for values in found] == [[3, 1, 2], [6, 4, 5]]
    with pytest.raises(ValueError, match="name somebody twice"):
        report.weights_in_order(person, weights.assign(person_id=[1, 2, 2]))
    for wrong in (weights.iloc[1:], weights.assign(person_id=[1, 2, 4])):
        with pytest.raises(ValueError, match="differ in [12] people"):
            report.weights_in_order(person, wrong)


def test_the_income_report_knows_when_the_step_is_on():
    def row(name):
        return {
            **{"name": name, "measure": "people_with_pay"},
            **{"comparator": 4_133_126.0, "model": 4_023_740.5},
            **{"difference": -109_385.5, "ratio": 4_023_740.5 / 4_133_126},
        }

    diagnostics = {"comparisons": [row("rsz_people_with_pay"), row("rsz_pay")]}
    before = deepcopy(income.ROWS)
    documents = {"comparisons": []}, diagnostics
    person = pd.DataFrame({"people_with_pay": [1] * 1_000})
    off = income.comparison_rows(*documents, person)
    on = income.comparison_rows(*documents, person, jobs=True)
    assert off == income.comparison_rows(*documents, person, jobs=False)
    assert off[0]["caveats"] == [
        "RSZ counts people employed in Belgium at a quarter end, wherever they live. "
        "Ours counts residents with any pay in the year."
    ]
    assert on[0]["caveats"] == [
        "RSZ counts people employed in Belgium on 31 March 2025, wherever they live: "
        "4,133,126. With the job step on, ours are residents only, averaged over 2025's "
        "four quarter ends: 4,023,740.5. So expect a ratio near 0.97."
    ]
    assert round(on[0]["ratio"], 2) == 0.97
    assert {**on[0], "caveats": None} == {**off[0], "caveats": None}
    assert on[1] == off[1]
    assert income.ROWS == before
