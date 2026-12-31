"""The report on Belgium's job step, on small tables worked out by hand.

Every person, weight and rate here is made up. The published figures are the ones that
the marks compare with. No build of Belgium has been measured.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter
from copy import deepcopy
from itertools import cycle, product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.transport.ordered_take_up import assign_ordered
from test_support.microcosm_build import be_self_employment_on as self_on
from test_support.paths import paths_for
from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator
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
#: What repeats a build's own steps. It only fits people who were really drawn.
REPEATS = {
    name: getattr(report, name) for name in ("_check_work_class", "_check_only_draw")
}


@pytest.fixture(autouse=True)
def tables_by_hand(monkeypatch):
    """Most tables here say by hand who works, so no build could give them.

    ``really_drawn`` puts the checks back for the tables that the kernels made.
    """
    for name in REPEATS:
        monkeypatch.setattr(report, name, lambda *_: None)


@pytest.fixture
def really_drawn(monkeypatch, tables_by_hand):
    for name, check in REPEATS.items():
        monkeypatch.setattr(report, name, check)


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
        "state": "off",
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
        {"sex": "female", "age": 25, "nonfarm": 900}
        | {"code": {"main": 1, "merged_classes": 1, "random_in_cell": 9}},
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
        (
            _set("main", "employment_income", 0.0),
            "main table, somebody has a Belgian job wi",
        ),
        (
            _set("main", "employment_income", 5.0, 1),
            "main table, somebody has pay without a Be",
        ),
        (
            _set("random_in_cell", "employment_income", 0.0),
            "In the random_in_cell table, somebody has a Belgian job without pay",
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
    return [*arguments, "--state", given["state"]]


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
        with pytest.raises(ValueError, match="person table hold other people"):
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
    off = income.comparison_rows(*documents, person, state="off")
    on = income.comparison_rows(*documents, person, jobs=True, state="off")
    assert off == income.comparison_rows(*documents, person, jobs=False, state="off")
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


# ---------------------------------------------------------------------------
# While the build says who is self-employed as main work
# ---------------------------------------------------------------------------

MAIN, FIRST, JOB = "self_employed_main_work", "wins_first_job_draw", "has_belgian_job"
DRAWS = {
    "first_receipt": "be.jobs.choose_women",
    "receipt": "be.jobs.choose",
    "main_work_receipt": "be.self.choose",
}
#: Each run's pool, and so its people with a job.
RUNS = ("main", "merged_classes", "random_in_cell")


@pytest.fixture(scope="module", autouse=True)
def pooled_rule():
    """Use the pooled rule for the original fixtures, including module setup."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(generator, "SPLIT_MOTHERS", False)
        yield


@pytest.fixture(scope="module")
def who_graph(tmp_path_factory):
    """The graph with the draw of main self-employment on. No test changes it."""
    with pytest.MonkeyPatch.context() as patch:
        path = tmp_path_factory.mktemp("who")
        self_on.turn_self_employment_on(patch, path, unemployment=False)
        return builder.documents()["transport_graph.json"]


def _assignment(graph, name):
    (row,) = (row for row in graph["nodes"] if row["id"] == name)
    return json.loads(row["params"]["assignment"])


def _who_country():
    """The made-up country, with young and older children and men of 25 to 49 alone."""
    return self_on.country(child_ages=(3, 14), men_alone=(27, 32, 37, 42, 47))


def _finish(made):
    """What a finished build adds: Belgian pay, couples and the surveyed households."""
    person, household = made["person"], made["household"]
    homes, grown = person["person_household_id"], person["age"] >= 18
    ids = person["person_id"].where(grown)
    pair = (grown.groupby(homes).transform("sum") == 2) & grown
    other = ids.groupby(homes).transform("sum") - ids
    nobody = pd.array([None] * len(person), "Int64")
    # One in three people with a job earns EUR 200 a day or more.
    pay = np.where(person["person_id"] % 3 == 0, HIGH, LOW)
    made["person"] = person.assign(
        employment_income=np.where(person[JOB], pay, 0.0),
        partner_person_id=other.where(pair).astype("Int64"),
        parent_1_person_id=nobody,
        parent_2_person_id=nobody,
    )
    made["household"] = household.assign(
        source_household_id=[
            f'[["int","2024"],["int","{home}"]]' for home in household["household_id"]
        ]
    )
    return made


@pytest.fixture(scope="module")
def who_runs(who_graph):
    """For each run, the finished tables and the receipts of its three draws."""
    found = {}
    for run in RUNS:
        graph = deepcopy(who_graph)
        pool = builder.job_pool_node(run)
        graph["nodes"] = [
            pool if row["id"] == pool["id"] else row for row in graph["nodes"]
        ]
        made = _who_country()
        receipts = self_on.who_works(graph, made)
        found[run] = _finish(made), receipts
    return found


@pytest.fixture
def who(who_graph, who_runs, really_drawn):
    """The arguments of ``jobs_report``, fresh for each test."""
    made, receipts = who_runs["main"]
    rates = {}
    for name in DRAWS.values():
        general = self_on.RATES[name]
        for cell in _assignment(who_graph, name)["cells"]:
            rate = self_on.RATES.get(cell["name"], general)
            rates |= dict.fromkeys(cell["numerator"], 1_000 * rate)
            rates |= dict.fromkeys(cell["denominator"], 1_000)
    person = made["person"].copy()
    ones = np.ones(len(person))
    return {
        "person": person,
        "household": made["household"].copy(),
        "starting": ones,
        "calibrated": ones.copy(),
        "rates": rates,
        "controls": None,
        "annual_factor": "224.1",
        "state": "who",
        "internal": True,
        **{key: deepcopy(receipts[name]) for key, name in DRAWS.items()},
    }


def _percent(counted, among):
    return 100 * counted[among].mean()


def _by_hand(person):
    """G, P, Q, T and H as the preview of the rule has them. Everybody weighs one."""
    table = person.set_index("person_id")
    homes = table["person_household_id"]
    child = table["age"] < 18
    children = child.groupby(homes).transform("sum")
    adults = (~child).groupby(homes).transform("sum")
    youngest = table["age"].groupby(homes).transform("min")
    works = table[JOB] | table[MAIN]
    prime, female = table["age"].between(25, 49), table["sex"] == "female"
    mate = table["partner_person_id"]
    back = mate.map(mate.dropna().to_dict())
    couple = (back == pd.Series(table.index, table.index)).fillna(False).astype(bool)
    mother = prime & female & (children > 0)
    men = prime & ~female
    alone, paired = mother & (adults == 1), mother & couple & (adults == 2)
    small, big = mother & (youngest < 6), mother & youngest.between(12, 17)
    father, childless = men & (children > 0), men & (children == 0)
    student = table["enrolled_full_time"] & table["age"].between(18, 24)
    counted = table["age"].between(18, 59) & ~student.groupby(homes).transform("all")
    idle = ~works.groupby(homes).transform("any")
    return {
        "G": _percent(works, alone) - _percent(works, paired),
        "P": _percent(works, small) - _percent(works, big),
        "Q": _percent(works, father) - _percent(works, childless),
        "T": _percent(table[MAIN], father) - _percent(table[MAIN], childless),
        "H": _percent(idle, counted),
    }


def test_the_report_repeats_the_builds_draws(who):
    """The made-up country runs through the real kernels, and every mark is there."""
    found = report.jobs_report(**who)
    assert found["state"] == "who"
    assert list(found["marks"]) == [
        "A",
        "A_first_draw",
        "A_main_work",
        "B",
        "C",
        "D",
        "D_self",
        "E",
        "F",
        "SELF",
        "G",
        "P",
        "P20",
        "Q",
        "T",
        "H",
        "I",
        "J",
        "side_people",
    ]
    kinds = {name: mark["kind"] for name, mark in found["marks"].items()}
    assert set(kinds.values()) == {"aim", "test", "check"}
    assert {name for name, kind in kinds.items() if kind == "test"} == set("QTIJ")
    assert kinds["P"] == kinds["P20"] == "aim"
    assert kinds["G"] == kinds["SELF"] == "aim" and kinds["H"] == "check"
    for mark, cells in (("A", 72), ("A_first_draw", 18), ("A_main_work", 78)):
        lines = _main(found, mark)["lines"]
        assert len(lines) == cells
        # Nobody in this country is 70 or over, so six cells of the job draw are empty.
        empty = [line["name"] for line in lines if line["model"] is None]
        assert len(empty) == (6 if mark == "A" else 0)
        assert all(name.endswith("70_plus") for name in empty)
        verdicts = {line["verdict"] for line in lines if line["name"] not in empty}
        assert verdicts == {"pass"}
    # In each region 40 of 100 lone mothers have a job and 10 work for themselves. Of
    # the other 100 mothers it is 55 and 10.
    lines = _lines(found, "G")
    assert lines["lone"]["model"] == pytest.approx(50)
    assert lines["partnered"]["model"] == pytest.approx(65)
    assert _main(found, "G")["verdict"] == "pass"
    line = _lines(found, "SELF")["18_and_over"]
    assert line["model"] == who["person"][MAIN].sum() > 0
    assert (line["published"], line["limit"]) == (740_800, 34_691.5)
    assert json.loads(json.dumps(found)) == found


def test_family_marks_match_preview(who):
    """The preview's definitions, written again here with pandas alone."""
    expected = _by_hand(who["person"])
    found = report.jobs_report(**who)
    for mark in "GPQT":
        name = report.GAPS[mark][0]
        assert _lines(found, mark)[name]["model"] == pytest.approx(expected[mark])
    assert _lines(found, "H")["18_to_59"]["model"] == pytest.approx(expected["H"])
    limits = {
        mark: _main(found, mark)["lines"][0]["limit"] for mark in ("G", *"PQTH", "P20")
    }
    assert limits == {"G": 7, "P": 4.5, "Q": 5.4, "T": 2.9, "H": 2.5, "P20": 4.5}
    published = [_main(found, mark)["lines"][0]["published"] for mark in "GPQTH"]
    assert published == [-14.5, -9.0, 10.8, 5.7, 10.8]


def _who_groups(people):
    """The groups of G, P, Q, T and H for people written by hand, and their weights."""
    table = _table(people)
    count = len(people)
    table = table.assign(
        take_up_seed=np.arange(count) / count,
        labour_force_status="employed",
        enrolled_full_time=[person.get("student", False) for person in people],
        women_household_group=[person.get("group", 0) for person in people],
        first_job_draw_class=0,
        second_job_draw_class=1,
        main_work_class=5,
        self_employed_main_work_class=0,
        **{
            FIRST: False,
            MAIN: [person.get("main", False) for person in people],
        },
    )
    if generator.SPLIT_MOTHERS:
        # In the hand-written families only lone mothers have a group.
        table["first_job_group"] = table["women_household_group"]
    household = _household(people)
    home = report._homes(table, household)
    made = report._people(table, "main")
    report._who_people(made, table, household, home, "main")
    return made, report._who_groups(made, home, HIGH)


def _gap(groups, mark, weights):
    return report._shares(groups, weights)[mark][report.GAPS[mark][0]]


#: The groups of a woman of 25 to 49: a lone mother, childless, or another mother.
LONE, CHILDLESS, OTHER = ({"group": code} for code in (1, 2, 3))


def test_g_needs_one_adult_or_two_who_name_each_other():
    woman, child = {"sex": "female", "age": 30}, {"age": 17}
    paid = {"pay": 20_000}
    people = [
        {**woman, **LONE, **paid, "home": 1, "calibrated": 60},
        {**child, "home": 1},
        {**woman, **LONE, "home": 2, "calibrated": 40},
        {**child, "home": 2},
        # Two couples. In the first the mother works for herself.
        {**woman, **OTHER, "main": True, "home": 3, "partner": 6, "calibrated": 80},
        {"home": 3, "partner": 5},
        {**child, "home": 3},
        {**woman, **OTHER, "home": 4, "partner": 9, "calibrated": 20},
        {"home": 4, "partner": 8},
        {**child, "home": 4},
        # A third adult at home.
        {**woman, **OTHER, "home": 5, "partner": 12, "calibrated": 900},
        {"home": 5, "partner": 11},
        {"home": 5, "age": 18},
        {**child, "home": 5},
        # The partner doesn't name her back.
        {**woman, **OTHER, "home": 6, "partner": 16, "calibrated": 900},
        {"home": 6},
        {**child, "home": 6},
        # The partner lives elsewhere, and another adult lives here.
        {**woman, **OTHER, "home": 7, "partner": 21, "calibrated": 900},
        {"home": 7},
        {**child, "home": 7},
        {"home": 8, "partner": 18},
        # Another survey year, and a woman of 50.
        {**woman, **LONE, "home": 9, "year": 2023, "calibrated": 900},
        {**child, "home": 9, "year": 2023},
        {"sex": "female", "age": 50, "home": 10, "calibrated": 900},
        {**child, "home": 10},
    ]
    _, groups = _who_groups(people)
    assert _gap(groups, "G", _weights(people, "calibrated")) == pytest.approx(60 - 80)


def test_the_youngest_child_at_home_decides_p():
    woman, paid = {"sex": "female", "age": 49, **LONE}, {"pay": 20_000}
    people = [
        # The younger of two children counts.
        {**woman, **paid, "home": 1, "calibrated": 30},
        {"home": 1, "age": 5},
        {"home": 1, "age": 14},
        {**woman, "home": 2, "calibrated": 70},
        {"home": 2, "age": 0},
        {**woman, **paid, "home": 3, "calibrated": 50},
        {"home": 3, "age": 12},
        {**woman, "home": 4, "calibrated": 50},
        {"home": 4, "age": 17},
        # Neither under 6 nor 12 to 17, or not a mother of 25 to 49.
        {**woman, "home": 5, "calibrated": 900},
        {"home": 5, "age": 6},
        {**woman, "home": 6, "calibrated": 900},
        {"home": 6, "age": 11},
        {"sex": "female", "age": 24, "home": 7, "calibrated": 900},
        {"home": 7, "age": 3},
        {**woman, **CHILDLESS, "home": 8, "calibrated": 900},
        # With other adults at home, and in any survey year.
        {**woman, **OTHER, **paid, "home": 9, "year": 2023, "calibrated": 100},
        {"home": 9, "age": 70},
        {"home": 9, "age": 4, "year": 2023},
    ]
    _, groups = _who_groups(people)
    expected = 100 * 130 / 200 - 50
    assert _gap(groups, "P", _weights(people, "calibrated")) == pytest.approx(expected)


def test_q_counts_all_work_and_t_only_self_employment():
    child, paid, own = {"age": 9}, {"pay": 20_000}, {"main": True}
    people = [
        {**paid, "home": 1, "calibrated": 80},
        {**child, "home": 1},
        {**own, "home": 2, "calibrated": 10},
        {**child, "home": 2},
        {"home": 3, "calibrated": 10},
        {**child, "home": 3},
        {**paid, "home": 4, "calibrated": 66, "age": 25},
        {**own, "home": 5, "calibrated": 4, "age": 49},
        {"home": 6, "calibrated": 30},
        {"home": 7, "calibrated": 900, "age": 50},
        # A US loss is no work.
        {"home": 8, "calibrated": 0, "nonfarm": -500},
    ]
    made, groups = _who_groups(people)
    weights = _weights(people, "calibrated")
    assert _gap(groups, "Q", weights) == pytest.approx(90 - 70)
    assert _gap(groups, "T", weights) == pytest.approx(10 - 4)
    assert not made.works[-1]


def test_h_leaves_out_homes_of_students_only():
    student = {"student": True, "age": 24, "sex": "male"}
    people = [
        {"home": 1, "calibrated": 10, "age": 59},
        # Only students, but one of them is 25. The next home is left out.
        {**student, "home": 2, "calibrated": 20},
        {**student, "home": 2, "calibrated": 20, "age": 25},
        {**student, "home": 3, "calibrated": 900},
        {**student, "home": 3, "calibrated": 900, "age": 18},
        # A student with a child.
        {**student, "home": 4, "calibrated": 5},
        {"home": 4, "calibrated": 900, "age": 1},
        # Somebody of 70 works for themselves, so this home isn't idle.
        {"home": 5, "calibrated": 45, "age": 30},
        {"home": 5, "calibrated": 900, "age": 70, "main": True},
    ]
    _, groups = _who_groups(people)
    share = report._shares(groups, _weights(people, "calibrated"))["H"]["18_to_59"]
    assert share == pytest.approx(55)


def test_d_reads_us_pay(who):
    """Not the codes: a paid student has another code in the second draw."""
    person = who["person"]
    job, main, us_pay = (person[name] for name in (JOB, MAIN, "has_us_pay"))
    student = job & us_pay & person["enrolled_full_time"]
    # Codes 5 to 8 were the last resort of one draw. Here 5 is a paid student.
    assert (person.loc[student, "belgian_job_class"] == 5).any()
    found = report.jobs_report(**who)
    line = _lines(found, "D")["overall, calibrated weights"]
    assert line["model"] == pytest.approx(100 * (job & ~us_pay).sum() / job.sum())
    old = 100 * person.loc[job, "belgian_job_class"].isin([5, 6, 7, 8]).mean()
    assert line["model"] != pytest.approx(old)
    assert _main(found, "D")["verdict"] == "miss"
    # Everybody whose main work is their own had a US profit in this country.
    profit = person["has_us_nonfarm_profit"] | person["has_us_farm_profit"]
    assert (profit | us_pay)[main].all()
    lines = _lines(found, "D_self").values()
    assert len(lines) == 4 and {line["model"] for line in lines} == {0}

    people = [
        {"main": True, "us_pay": True},
        {"main": True, "us_pay": False, "nonfarm": 5},
        {"main": True, "us_pay": False, "nonfarm": -5, "farm": 1},
        {"main": True, "us_pay": False, "nonfarm": -5},
        {"us_pay": False},
    ]
    made, _ = _who_groups(people)
    assert (made.last_self & made.main).tolist() == [False] * 3 + [True, False]


def test_work_is_one_of_the_two_flags(who):
    """A US profit or loss alone is no work, and pay is all that anybody earns."""
    person = who["person"]
    made = report._people(person, "main")
    home = report._homes(person, who["household"])
    report._who_people(made, person, who["household"], home, "main")
    assert (made.works == (person[JOB] | person[MAIN])).all()
    assert (made.earned == person["employment_income"]).all()
    amounts = person[["nonfarm_self_employment_income", "farm_self_employment_income"]]
    assert ((amounts != 0).any(axis=1) & ~made.works).any()
    # The groups by household are the builder's, and so are the cells of all draws.
    for cell, name, code in (
        (made.first_cell, "be.jobs.choose_women", made.original),
        (made.job_cell, "be.jobs.choose", made.job_code),
        (made.main_cell, "be.self.choose", made.main_code),
    ):
        key = next(key for key, node in DRAWS.items() if node == name)
        for place, row in enumerate(who[key]["cells"]):
            assert (cell == place).sum() == row["people"]
            for item in row["classes"]:
                inside = (cell == place) & (code == item["class"])
                assert inside.sum() == item["rows_available"]


def _distance(person, mark):
    published = report.WHO_PUBLISHED[mark][report.GAPS[mark][0]][0]
    return abs(_by_hand(person)[mark] - published)


def test_both_random_controls_are_the_kernels(who, who_graph):
    """The kernel's own random mode gives the same people as the report."""
    found = report.jobs_report(**who)["against_chance"]
    (row,) = (row for row in who_graph["nodes"] if row["id"] == "be.self.choose")
    row = deepcopy(row)
    assignment = json.loads(row["params"]["assignment"]) | {"mode": "control"}
    row["params"]["assignment"] = json.dumps(assignment)
    bare = who["person"].drop(columns=[MAIN, "self_employed_main_work_class"])
    adults = ~bare[JOB] & (bare["age"] >= 18)
    anybody = pd.Series(np.where(adults, 1, 5), bare.index, dtype="int64")
    pools = {
        "everybody_without_a_job": anybody,
        "eligible_classes": bare["main_work_class"],
    }
    for name, pool in pools.items():
        made = {"person": bare.assign(main_work_class=pool)}
        self_on.run_draw(row, made, self_on.RATES)
        assert (made["person"][MAIN] != who["person"][MAIN]).any()
        for mark in "PQT":
            assert found["marks"][mark][name] == pytest.approx(
                _distance(made["person"], mark)
            )
    for mark, line in found["marks"].items():
        assert line["rule"] == pytest.approx(_distance(who["person"], mark))
        closer = line["rule"] < line["everybody_without_a_job"]
        # The first control decides. Equal is a miss.
        assert line["verdict"] == ("pass" if closer else "miss")
    # G reads an aim now, so nobody compares it with chance.
    assert list(found["marks"]) == list("PQT")


def test_p20_repeats_all_three_draws(monkeypatch, who, who_graph):
    """Two sets instead of 20: the same draws through the kernel, on other streams."""
    assert report.SETS[0] == ":p01" and report.SETS[-1] == ":p20"
    assert len(set(report.SETS)) == 20
    monkeypatch.setattr(report, "SETS", (":p01", ":p02"))
    distances = []
    for tag in report.SETS:
        graph = deepcopy(who_graph)
        for row in graph["nodes"]:
            if row["id"] in DRAWS.values():
                assignment = json.loads(row["params"]["assignment"])
                assignment["stream"] += tag
                row["params"]["assignment"] = json.dumps(assignment)
        made = _who_country()
        self_on.who_works(graph, made)
        person = _finish(made)["person"]
        assert (person[MAIN] != who["person"][MAIN]).any()
        distances.append(_distance(person, "P"))
    found = report.jobs_report(**who)
    (line,) = _main(found, "P20")["lines"]
    assert line["model"] == line["distance"] == pytest.approx(np.mean(distances))
    assert line["verdict"] == ("pass" if np.mean(distances) <= 4.5 else "miss")
    twenty = found["against_chance"]["twenty_sets"]
    assert twenty["sets_that_the_graph_refuses"] == {}
    assert twenty["marks"]["P"]["rule"] == line["model"]
    assert twenty["marks"]["P"]["sets_that_pass"] == sum(d <= 4.5 for d in distances)


def test_a_set_that_the_graph_refuses_does_not_count(monkeypatch, who):
    """One of three sets is refused. The other two alone give no mean."""
    monkeypatch.setattr(report, "SETS", (":p01", ":p07", ":p08"))
    whole = report.jobs_report(**who)
    assert _main(whole, "P20")["verdict"] in ("pass", "miss")
    draw_all, why = report._draw_all, "jobs: a winner of the first draw has no job"

    def refused(people, declared, weights, tag=""):
        if tag == ":p07":
            return SimpleNamespace(refused=[why])
        return draw_all(people, declared, weights, tag)

    monkeypatch.setattr(report, "_draw_all", refused)
    found = report.jobs_report(**who)
    assert _main(found, "P20")["verdict"] == "not measured"
    twenty = found["against_chance"]["twenty_sets"]
    assert twenty["sets_that_the_graph_refuses"] == {":p07": [why]}
    for mark in "PQT":
        assert set(twenty["marks"][mark].values()) == {"not measured"}
    # The build's own draws are measured as before, but they may not be refused.
    assert found["against_chance"]["marks"] == whole["against_chance"]["marks"]
    monkeypatch.setattr(report, "_draw_all", lambda *_: SimpleNamespace(refused=[why]))
    with pytest.raises(ValueError, match="would refuse the main run's own draws"):
        report.jobs_report(**who)


def _two_job_draws(rates):
    """Four lone mothers of one first-draw cell, and two other mothers.

    The first draw takes the two with US pay, who are both in the first job cell. The
    second job cell has the other two and two women who may still get its job.
    """
    lone = np.arange(6) < 4
    young = np.arange(6) < 2
    people = SimpleNamespace(
        seeds=(np.arange(6) + 0.5) / 6,
        ids=np.arange(1, 7),
        age=np.where(young, 27, 32),
        group=np.where(lone, LONE["group"], OTHER["group"]),
        original=np.where(young, 1, 5),
        us_pay=young,
        us_profit=np.zeros(6, dtype=bool),
        employed=np.ones(6, dtype=bool),
        student=np.zeros(6, dtype=bool),
        first_cell=np.where(lone, 0, -1),
        job_cell=np.where(young, 0, 1),
        main_cell=np.zeros(6, dtype=int),
    )
    declared = {
        "first": SimpleNamespace(names=["lone"], rates=np.array([0.5])),
        "jobs": SimpleNamespace(names=["young", "older"], rates=np.array(rates)),
        "main": SimpleNamespace(names=["all"], rates=np.array([1 / 6])),
    }
    return report._draw_all(people, declared, np.ones(6))


def test_a_winner_without_a_job_ends_a_repeat_before_the_third_draw():
    """Every cell has people enough, but one employee cell can't hold both winners."""
    found = _two_job_draws([0.5, 0.25])
    assert found.first.tolist() == [True, True, False, False, False, False]
    assert found.job[:2].sum() == 1 and found.job[2:].sum() == 1
    assert found.refused == ["jobs: a winner of the first draw has no job"]
    assert not hasattr(found, "rule")
    # The shorter run is farther away, so both winners keep their jobs.
    found = _two_job_draws([0.99, 0.25])
    assert found.refused == [] and found.job[:2].all()
    # With room for both, all three draws are made.
    found = _two_job_draws([1.0, 0.25])
    assert found.refused == [] and found.job[:2].all() and found.rule.sum() == 1
    # A cell without people enough is refused too, as in the graph.
    found = _two_job_draws([1.0, 0.75])
    assert found.refused == ["jobs, older: too few people"]
    assert not hasattr(found, "rule")


def test_the_split_stops_before_the_second_draw_only_if_a_winner_would_lose(
    monkeypatch,
):
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", True)
    found = _two_job_draws([0.75, 0.25])
    assert found.refused == ["jobs, young: shortage of jobs for first-draw winners"]
    assert not hasattr(found, "job")
    found = _two_job_draws([0.76, 0.25])
    assert found.refused == [] and found.job[:2].all()


def test_a_lost_winner_with_room_is_still_a_fault(monkeypatch):
    fill = report._fill

    def drop_one(cell, declared, *args):
        chosen, short = fill(cell, declared, *args)
        if declared.names == ["young", "older"]:
            chosen[0] = False
        return chosen, short

    monkeypatch.setattr(report, "_fill", drop_one)
    found = _two_job_draws([1.0, 0.25])
    assert found.first[0] and not found.job[0]
    assert found.refused == ["jobs: a winner of the first draw has no job"]
    assert not hasattr(found, "rule")
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", True)
    found = _two_job_draws([1.0, 0.25])
    assert found.refused == ["jobs, young: fault, a first-draw winner has no job"]
    assert not hasattr(found, "rule")


def test_a_cell_where_nobody_was_chosen_is_no_perfect_cell():
    """Two cells hold people, and the second has nobody with a job."""
    cell, chosen = np.array([0, 0, 1]), np.array([True, True, False])
    weights = {"calibrated": np.ones(3)}

    def lines(last, chosen=chosen, who=True):
        last = np.array([last, False, False])
        return report._mark_d(last, chosen, cell, ["a", "b"], weights, who)

    overall, highest = lines(False)
    assert (overall["verdict"], highest["verdict"]) == ("pass", "not measured")
    assert report._verdict([overall, highest]) == "not measured"
    # A cell that misses is a miss, whatever the empty one holds.
    assert lines(True)[1]["verdict"] == "miss"
    full = np.array([True, True, True])
    assert [line["verdict"] for line in lines(False, full)] == ["pass", "pass"]
    # The name of the worst cell stands apart, so that a public report can drop it.
    assert (highest["name"], highest["cell"]) == (
        "highest cell, calibrated weights",
        "a",
    )
    # A build without the step keeps its old lines.
    old = lines(False, who=False)[1]
    assert (old["name"], old["verdict"]) == (
        "highest cell, a, calibrated weights",
        "pass",
    )
    assert "cell" not in old


def test_rounding_alone_is_never_a_miss_nor_closer_than_chance(monkeypatch, who):
    """Distances that differ from the limit, or from each other, in the tenth digit."""
    line = report._line("x", 1.0, 0.0, 4.5 * (1 + 5e-10), 4.5)
    assert line["verdict"] == "pass"
    line = report._line("x", 1.0, 0.0, 4.5 * (1 + 2e-9), 4.5)
    assert line["verdict"] == "miss"

    monkeypatch.setattr(report, "SETS", (":p01",))
    distances = cycle(4.5 * (1 + part) for part in (5e-10, 8e-10, 8e-10))
    monkeypatch.setattr(report, "_distance", lambda *_: next(distances))
    found = report.jobs_report(**who)
    assert _main(found, "P20")["verdict"] == "pass"
    twenty = found["against_chance"]["twenty_sets"]["marks"]["P"]
    assert twenty["sets_that_pass"] == 1
    assert twenty["sets_closer_than_everybody_without_a_job"] == 0
    assert {row["verdict"] for row in found["against_chance"]["marks"].values()} == {
        "miss"
    }

    count = _lines(found, "side_people")["all_ages"]["model"]
    assert count > 0
    for edge, verdict in ((5e-10, "pass"), (2e-9, "miss")):
        for low, high in (
            (count * (1 + edge), 9 * count),
            (0, count * (1 - edge)),
        ):
            monkeypatch.setattr(report, "SIDE_RANGE", [low, high])
            found = report.jobs_report(**who)
            assert _main(found, "side_people")["verdict"] == verdict


@pytest.fixture
def with_controls(who, who_runs):
    controls = {run: who_runs[run][0]["person"].copy() for run in RUNS[1:]}
    return who | {"controls": controls}


def test_controls_read_original_classes(with_controls):
    """In the second draw code 2 is the old code 1, so it says nothing of a control."""
    tables = with_controls["controls"]
    for table in tables.values():
        assert table["belgian_job_class"].isin([2, 3, 4]).any()
    found = report.jobs_report(**with_controls)
    verdicts = {
        mark: {run: row["verdict"] for run, row in found["marks"][mark]["runs"].items()}
        for mark in ("A", "D", "P20")
    }
    # Six cells of the country are empty, in every run.
    assert verdicts["A"] == dict.fromkeys(RUNS, "not measured")
    assert verdicts["D"]["random_in_cell"] == "not measured"
    assert verdicts["D"]["merged_classes"] != "not measured"
    assert [verdicts["P20"][run] for run in RUNS[1:]] == ["not measured"] * 2
    # G is an aim now, so chance is measured on I and J alone.
    assert list(found["against_random"]["marks"]) == ["I", "J"]
    assert "on I and J" in found["against_random"]["label"]

    first = tables["merged_classes"].index[0]
    for run, code, message in (
        ("merged_classes", 2, "merged_classes table has codes 2 to 4"),
        ("random_in_cell", 4, "random_in_cell table has codes 2 to 4"),
        ("random_in_cell", 5, "has codes 5 to 8"),
    ):
        table = tables[run].copy()
        table.loc[first, "us_work_class"] = code
        changed = with_controls | {"controls": {**tables, run: table}}
        with pytest.raises(ValueError, match=message):
            report.jobs_report(**changed)


def _give_somebody_else_the_job(given):
    """Two men of one cell and class change places: the job and its pay move."""
    table = given.copy()
    men = table[(table["sex"] == "male") & (table["age"] >= 20)]
    if MAIN in men:
        men = men[~men[MAIN]]
    pairs = [
        (group.index[group[JOB]], group.index[~group[JOB]])
        for _, group in men.groupby(
            ["region_nuts1", "us_work_class", "belgian_job_class", men["age"] // 5]
        )
    ]
    winner, loser = next(
        (won[0], lost[0]) for won, lost in pairs if len(won) and len(lost)
    )
    for name in (JOB, "employment_income"):
        table.loc[[winner, loser], name] = table.loc[[loser, winner], name].to_numpy()
    return table


@pytest.fixture
def one_draw_and_receipts(who, who_runs):
    """The arguments of a build without the self-employment step, really drawn.

    And the receipt of each run. The report only gets the main run's.
    """
    rates = {
        name: value
        for name, value in who["rates"].items()
        if name.partition("__")[0]
        in (
            "rsz_employees_by_residence_region_sex_age",
            "statbel_residents_by_region_sex_job_age",
        )
    }
    assert len(rates) == 360
    rows = [
        SimpleNamespace(
            name=name,
            value=value,
            entity="person",
            metadata={"ledger_measure_unit": "people"},
        )
        for name, value in rates.items()
    ]
    tables, receipts = {}, {}
    for run in RUNS:
        person = who_runs[run][0]["person"]
        person = person.drop(
            columns=[
                name
                for name in (
                    *builder.SELF_READERS,
                    *builder.job_assignment()["outputs"].values(),
                )
                if name in person
            ]
        )
        # Nobody in the made-up country has both US pay and a profit. Some do here: the
        # job step's classes keep them, and the random run bars them.
        both = person["has_us_pay"] & (person["age"] >= 18)
        both &= person["person_id"] % 7 == 0
        assert both.any() and not person.loc[both, "has_us_nonfarm_profit"].any()
        person.loc[both, "nonfarm_self_employment_income"] = 900.0
        person.loc[both, "has_us_nonfarm_profit"] = True
        if run == "random_in_cell":
            person.loc[both, "us_work_class"] = 9
        weights = np.ones(len(person))
        written, receipts[run] = assign_ordered(
            person, builder.job_assignment("off"), weights=weights, rows=rows
        )
        person = person.assign(**written)
        pay = np.where(person["person_id"] % 3 == 0, HIGH, LOW)
        tables[run] = person.assign(
            employment_income=np.where(person[JOB], pay, 0.0), **{CONTRIBUTIONS: 0.0}
        )
    given = {
        **{name: who[name] for name in ("household", "starting", "calibrated")},
        "person": tables.pop("main"),
        "controls": tables,
        "rates": rates,
        "receipt": receipts["main"],
        "annual_factor": "224.1",
        "state": "off",
        "internal": True,
    }
    return given, receipts


@pytest.fixture
def one_draw(one_draw_and_receipts):
    return one_draw_and_receipts[0]


def test_the_only_job_draw_is_repeated_for_every_run(one_draw):
    """Without the self-employment step too, a control must be the run it is called."""
    found = report.jobs_report(**one_draw)
    assert found["against_random"] is not None
    tables = one_draw["controls"]

    def refused(message, **changed):
        with pytest.raises(ValueError, match=message):
            report.jobs_report(**one_draw | {"controls": tables | changed})

    refused(
        "merged_classes table has another us_work_class",
        merged_classes=tables["random_in_cell"],
    )
    # US pay and a US profit: class 1 to 4 in the main run, and barred at random.
    both = (
        one_draw["person"]["has_us_pay"] & one_draw["person"]["has_us_nonfarm_profit"]
    )
    table = tables["random_in_cell"].copy()
    assert (table.loc[both, "us_work_class"] == 9).all()
    place = both.index[both & (one_draw["person"]["age"] >= 18)][0]
    table.loc[place, ["us_work_class", "belgian_job_class"]] = 1
    refused("random_in_cell table has another us_work_class", random_in_cell=table)
    for run, table in tables.items():
        changed = _give_somebody_else_the_job(table)
        refused(f"another has_belgian_job than the {run} run's", **{run: changed})
        for name, value in (
            ("take_up_seed", -0.5),
            ("nonfarm_self_employment_income", -0.5),
            ("usual_weekly_hours", 7.0),
            ("weeks_looking_for_work", 7),
        ):
            changed = table.copy()
            changed.loc[changed.index[0], name] = value
            refused(f"The {run} table has another {name}", **{run: changed})
        refused(
            f"The {run} table has another take_up_seed",
            **{run: table.drop(columns="take_up_seed")},
        )


@pytest.mark.parametrize("controls", [True, False])
def test_the_main_run_is_repeated_with_and_without_controls(one_draw, controls):
    given = one_draw if controls else one_draw | {"controls": None}
    report.jobs_report(**given)

    def refused(message, person=None, **changed):
        if person is not None:
            changed["person"] = person
        if controls and person is not None:
            # The controls agree with it, so only the check on this run can see it.
            changed["controls"] = {
                run: table.assign(
                    **{
                        name: person[name]
                        for name in report.DONOR_COLUMNS
                        if name in person
                    }
                ).drop(
                    columns=[
                        name for name in report.DONOR_COLUMNS if name not in person
                    ]
                )
                for run, table in given["controls"].items()
            }
        with pytest.raises(ValueError, match=message):
            report.jobs_report(**given | changed)

    person = given["person"]
    refused(
        "another has_belgian_job than the main run's",
        _give_somebody_else_the_job(person),
    )
    refused("no take_up_seed", person.drop(columns="take_up_seed"))
    for name in ("has_us_pay", "enrolled_full_time"):
        refused(
            f"main table, {name} must be true or false",
            person.assign(**{name: 2 * person[name].astype("int64")}),
        )
    refused(
        "usual_weekly_hours must be finite", person.assign(usual_weekly_hours=np.inf)
    )
    refused(
        "main table has no .'usual_weekly_hours'",
        person.drop(columns="usual_weekly_hours"),
    )
    # The draw reads us_work_class. The other column is only its copy.
    barred = person.copy()
    place = barred.index[(barred["us_work_class"] == 6) & ~barred[JOB]][0]
    barred.loc[place, "us_work_class"] = 9
    refused("main table has another us_work_class", barred)
    copied = person.copy()
    copied.loc[place, "belgian_job_class"] = 9
    refused("another belgian_job_class than the main run's", copied)
    # The report prints what the receipt says of each class.
    receipt = deepcopy(given["receipt"])
    row = next(row for row in receipt["cells"] if row["classes"][0]["available"])
    row["classes"][0]["available"] += 1
    refused("available of class 1", receipt=receipt)


@pytest.mark.parametrize("run", ["merged_classes", "random_in_cell"])
def test_a_control_never_passes_for_the_main_run(
    one_draw_and_receipts, with_controls, who_runs, run
):
    """Its own receipt comes with it, and both genuine controls stay in place."""
    given, receipts = one_draw_and_receipts
    changed = {"person": given["controls"][run], "receipt": receipts[run]}
    with pytest.raises(ValueError, match="main table has another us_work_class"):
        report.jobs_report(**given | changed)
    made, own = who_runs[run]
    changed = {"person": made["person"].copy()}
    changed |= {key: deepcopy(own[name]) for key, name in DRAWS.items()}
    with pytest.raises(ValueError, match="main table has another us_work_class"):
        report.jobs_report(**with_controls | changed)


def test_a_control_with_another_loss_is_refused(with_controls):
    """A loss moves no draw, but it counts as side work."""
    tables = with_controls["controls"]
    for run, given in tables.items():
        table = given.copy()
        winner = table.index[
            table[JOB] & (table["nonfarm_self_employment_income"] == 0)
        ][0]
        table.loc[winner, "nonfarm_self_employment_income"] = -1.0
        changed = with_controls | {"controls": {**tables, run: table}}
        with pytest.raises(ValueError, match=f"{run} table has another nonfarm"):
            report.jobs_report(**changed)


def test_a_control_is_repeated_like_the_main_run(with_controls):
    """Its classes, its answers and its people must all be that control's own."""
    tables = with_controls["controls"]

    def refused(message, **changed):
        with pytest.raises(ValueError, match=message):
            report.jobs_report(**with_controls | {"controls": tables | changed})

    # One table under both names holds no code that either name rules out.
    chance = tables["random_in_cell"]
    assert not chance["us_work_class"].isin([2, 3, 4, 5, 6, 7, 8]).any()
    refused("merged_classes table has another us_work_class", merged_classes=chance)

    # A class that the run doesn't give, though the code itself is allowed.
    table = chance.copy()
    row = table.index[(table["us_work_class"] == 1) & (table["age"] >= 18)][0]
    table.loc[row, "us_work_class"] = 9
    refused("random_in_cell table has another us_work_class", random_in_cell=table)

    for run, given in tables.items():
        table = _give_somebody_else_the_job(given)
        refused(
            f"another has_belgian_job than the {run} run's|"
            f"another self_employed_main_work_class than the {run} run's|"
            f"another main_work_class than the {run} run's",
            **{run: table},
        )

        table = given.copy()
        table["take_up_seed"] = table["take_up_seed"].to_numpy()[::-1]
        refused(
            f"The {run} table has another take_up_seed than the main", **{run: table}
        )


def test_receipt_reads_second_draw(who):
    """A winner of the first draw is class 1, whatever US class she had."""
    person = who["person"]
    promoted = person[FIRST] & (person["us_work_class"] > 1)
    assert promoted.any() and (person.loc[promoted, "belgian_job_class"] == 1).all()
    report.jobs_report(**who)
    changes = {
        "first_receipt": ("the first job draw", "be1__lone_mothers__25_49"),
        "receipt": ("the job draw", "be2__female__25_29"),
        "main_work_receipt": ("the main-work draw", "be3__men__60_64"),
    }
    for key, (label, name) in changes.items():
        for change, message in (
            (lambda row: row.update(rate=row["rate"] + 0.01), "rate"),
            (lambda row: row.update(got=row["got"] + 1), "got"),
            (lambda row: row.update(wanted=row["wanted"] + 1), "wanted"),
            (
                lambda row: row["classes"][0].update(available=0),
                "available of class 1",
            ),
            (lambda row: row["classes"][0].update(taken=0), "taken of class 1"),
        ):
            receipt = deepcopy(who[key])
            (row,) = (row for row in receipt["cells"] if row["cell"] == name)
            change(row)
            with pytest.raises(ValueError, match=f"of {label}: its {message} doesn't"):
                report.jobs_report(**who | {key: receipt})
    with pytest.raises(ValueError, match="of the first job draw is missing"):
        report.jobs_report(**who | {"first_receipt": None})
    with pytest.raises(ValueError, match="must hold its 18 cells"):
        report.jobs_report(**who | {"first_receipt": who["receipt"]})
    other = who["main_work_receipt"] | {"stream": "be:self:v1"}
    with pytest.raises(ValueError, match="another stream or mode"):
        report.jobs_report(**who | {"main_work_receipt": other})


def _a_winner_without_a_job(given):
    person = given["person"]
    row = person.index[person[FIRST]][0]
    person.loc[row, JOB] = False
    person.loc[row, "employment_income"] = 0.0


def _another_main_worker(given):
    """Two people of one cell, class and weight trade places. Every total stays."""
    person = given["person"]
    group = person[
        (person["region_nuts1"] == "BE1")
        & (person["women_household_group"] == LONE["group"])
        & (person["main_work_class"] == 1)
    ]
    for flag in (True, False):
        row = group.index[group[MAIN] == flag][0]
        person.loc[row, MAIN] = not flag


def _a_child_at_work(given):
    person = given["person"]
    person.loc[person.index[person["age"] == 14][0], MAIN] = True


def _another_household_group(given):
    person = given["person"]
    row = person.index[person["women_household_group"] == LONE["group"]][0]
    person.loc[row, "women_household_group"] = OTHER["group"]


def _a_rate_less(given):
    given["rates"].pop(builder.main_work_name("BE1", "men", "25_29"))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_a_winner_without_a_job, "won the first job draw and has no Belgian job"),
        (_another_main_worker, "gives another self_employed_main_work than"),
        (_a_child_at_work, "somebody under 18 has main work"),
        (_another_household_group, "women_household_group doesn't fit the ages"),
        (_a_rate_less, "The rates lack .*be1__men__25_29"),
        (
            lambda given: given["person"].drop(columns="take_up_seed", inplace=True),
            "the main table has no .'take_up_seed'",
        ),
        (
            lambda given: given["person"].drop(columns=MAIN, inplace=True),
            "The state is 'who', but the main table has no .'self_employed_main_work'",
        ),
        (lambda given: given.update(state="off"), "The state is 'off', but the main"),
        (lambda given: given.update(state=None), "The state must be 'off' or 'who'"),
    ],
)
def test_a_build_that_says_who_is_refused(who, change, message):
    change(who)
    with pytest.raises(ValueError, match=message):
        report.jobs_report(**who)


def test_one_draw_takes_no_other_receipt():
    """While the step is off, nothing of it is read or written."""
    given = _given(_country())
    found = report.jobs_report(**given)
    assert not {"state", "against_chance", "main_work_cells"} & found.keys()
    assert not any("kind" in mark for mark in found["marks"].values())
    for changed in ({"first_receipt": {}}, {"main_work_receipt": {}}):
        with pytest.raises(ValueError, match="has one job draw"):
            report.jobs_report(**given, **changed)
    with pytest.raises(ValueError, match="The state is 'who', but the main table"):
        report.jobs_report(**given | {"state": "who"})
    # A control of another state is no control.
    given = _given(_three_runs(), controls=True)
    given["controls"]["merged_classes"][MAIN] = False
    with pytest.raises(ValueError, match="but the merged_classes table holds"):
        report.jobs_report(**given)


def test_the_marks_of_two_things_that_exclude_each_other(who):
    """Mark E counts rows, also when unemployment runs in the same build."""
    lines = _lines(report.jobs_report(**who), "E")
    assert lines["a Belgian job and main self-employment"]["verdict"] == "pass"
    assert lines["both unemployment benefits"]["verdict"] == "not measured"
    person = who["person"]
    person["receives_unemployment_benefit"] = False
    person["receives_unemployment_benefit_as_jobseeker"] = False
    person["receives_unemployment_benefit_other"] = False
    found = report.jobs_report(**who)
    assert _main(found, "E")["verdict"] == "pass" and len(_lines(found, "E")) == 4
    row = person.index[person[MAIN]][0]
    person.loc[row, "receives_unemployment_benefit"] = True
    found = report.jobs_report(**who)
    assert _missed(found, "E") == ["main self-employment and an unemployment benefit"]


def _figures(value):
    """Every number anywhere in a document."""
    if isinstance(value, dict | list):
        items = value.values() if isinstance(value, dict) else value
        return {number for item in items for number in _figures(item)}
    return {value} if isinstance(value, int | float) else set()


def test_the_public_report_of_that_state_holds_verdicts_only(with_controls):
    """Every verdict stays. Every number in it is a published one or a fixed limit."""
    full = report.jobs_report(**with_controls)
    public = report.jobs_report(**with_controls | {"internal": False})
    assert _verdicts(public) == _verdicts(full)
    assert public["notice"].startswith("Verdicts only")
    assert set(public) == {
        *("notice", "state", "marks", "against_chance", "against_random"),
        *("aimed_at", "limits_of_the_count"),
    }
    fixed, cells = set(), ("A", "A_first_draw", "A_main_work")
    for name, mark in public["marks"].items():
        assert "at_starting_weights" not in json.dumps(mark)
        for run, found in mark["runs"].items():
            wanted = full["marks"][name]["runs"][run]["lines"]
            assert len(found["lines"]) == len(wanted)
            for line, whole in zip(found["lines"], wanted, strict=True):
                # The number wanted in a cell, and its limit, come from the model.
                if name in cells:
                    assert line.keys() == {"name", "verdict"}
                    continue
                assert line.keys() == {"name", "published", "limit", "verdict"}
                fixed |= _figures([whole["published"], whole["limit"]])
    assert _figures(public) == fixed
    # Not even the name of the worst cell of D.
    assert [line["name"] for line in _main(public, "D")["lines"]] == [
        f"{what}, {when} weights"
        for when in ("starting", "calibrated")
        for what in ("overall", "highest cell")
    ]
    for block in (public["against_chance"], public["against_random"]):
        assert block.keys() == {"label", "verdict", "marks"}
        assert all(row.keys() == {"verdict"} for row in block["marks"].values())


def test_copies_of_one_surveyed_person_count_once():
    person = pd.DataFrame(
        {
            "source_household_id": ["a", "a", "a", "b"],
            "take_up_seed": [0.1, 0.1, 0.2, 0.1],
        }
    )
    assert income.surveyed_people(person).tolist() == [0, 0, 1, 2]
    for column in person:
        with pytest.raises(ValueError, match=f"has no .'{column}'"):
            income.surveyed_people(person.drop(columns=column))
        with pytest.raises(ValueError, match="Somebody has no"):
            income.surveyed_people(person.assign(**{column: [None, 1, 1, 1]}))


def test_the_command_reads_the_three_receipts(who, tmp_path):
    frames = {
        "person": who["person"],
        "household": who["household"],
        "weights": pd.DataFrame(
            {
                "person_id": who["person"]["person_id"],
                "starting": who["starting"],
                "calibrated": who["calibrated"],
            }
        ),
    }
    documents = {
        "rates": who["rates"],
        "receipt": who["receipt"],
        "first-receipt": who["first_receipt"],
        "main-work-receipt": who["main_work_receipt"],
        "earnings-bands": {"annual_factor": who["annual_factor"]},
    }
    arguments = ["--internal", "--out", str(tmp_path / "out.json")]
    for name, table in frames.items():
        table.to_parquet(tmp_path / f"{name}.parquet")
        arguments += [f"--{name}", str(tmp_path / f"{name}.parquet")]
    for name, document in documents.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(document))
        arguments += [f"--{name}", str(tmp_path / f"{name}.json")]
    # Nothing is written before somebody says the state, or with the wrong one.
    with pytest.raises(SystemExit):
        report.main(arguments)
    with pytest.raises(ValueError, match="The state is 'off'"):
        report.main([*arguments, "--state", "off"])
    assert not (tmp_path / "out.json").exists()
    report.main([*arguments, "--state", "who"])
    made = json.loads((tmp_path / "out.json").read_text())
    assert made == json.loads(json.dumps(report.jobs_report(**who)))


# After P20, published evidence changed the plan. R became an aim. Each new
# test reads the main run once, and none of the three shows its figures.
FAMILY = ("R", "couples_both_work", "men_large_families")


@pytest.fixture
def split(monkeypatch):
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", True)


def _families(mark, gap):
    """Only pooling three and four, and excluding one, gives the intended gap."""
    people, weights = [], []
    lone = next(g.code for g in generator.women_groups() if g.name == "lone_6_plus")
    for size, share in ((1, 20), (2, 80), (3, 90 + gap), (4, 70 + gap)):
        for works, weight in ((True, share), (False, 100 - share)):
            home = len(people) + 1
            age = 25 if size >= 3 else 49
            if mark == "couples_both_work":
                adults = [
                    {"partner": home + 1, "age": 55, "pay": 30},
                    {"partner": home, "age": 51, "sex": "female", "main": works},
                ]
            elif mark == "R":
                adults = [{"age": age, "sex": "female", "group": lone, "main": works}]
            else:
                adults = [{"age": age, "pay": 30 if works else 0}]
            rows = [*adults, *[{"age": 17}] * size]
            year = 2025 if size >= 3 else 2024
            people += [row | {"home": home, "year": year} for row in rows]
            weights += [weight] * len(rows)
    return people, np.array(weights, dtype=float)


@pytest.mark.parametrize(
    ("mark", "target", "limit"),
    [
        ("R", -18.5, 9.2),
        (
            "couples_both_work",
            100 * (874 / 1442 - 3097 / 3794),
            50 * (3097 / 3794 - 874 / 1442),
        ),
        ("men_large_families", -8.9, 4.45),
    ],
)
@pytest.mark.parametrize("direction", [-1, 1])
def test_the_family_limits_and_empty_groups(split, mark, target, limit, direction):
    for extra, expected in ((0, "pass"), (0.00001, "miss")):
        rows, weights = _families(mark, target + direction * (limit + extra))
        people, _ = _who_groups(rows)
        assert report._family_verdict(mark, people, weights) == expected
        for absent in (people.children == 2, people.children >= 3):
            empty = np.where(absent, 0, weights)
            assert report._family_verdict(mark, people, empty) == "not measured"


@pytest.mark.parametrize(
    "fault", ["one way", "another home", "early year", "self", "child of 19"]
)
def test_only_recent_mutual_partners_at_home_count(split, fault):
    rows, weights = _families("couples_both_work", -21)
    homes = sorted({row["home"] for row in rows if row["year"] == 2025})
    if fault == "child of 19":
        rows += [{"home": home, "age": 19, "year": 2025} for home in homes]
        weights = np.append(weights, [weights[home - 1] for home in homes])
    for row in rows:
        if row["year"] != 2025:
            continue
        if fault == "early year":
            row["year"] = 2023
        if "partner" not in row:
            continue
        if fault == "one way" and "main" in row:
            row.pop("partner")
        if fault == "another home":
            # Exchange couples' links in pairs, keeping them reciprocal.
            other = homes[homes.index(row["home"]) ^ 1]
            row["partner"] += other - row["home"]
        if fault == "self":
            row["partner"] = row["home"] + int("main" in row)
    people, _ = _who_groups(rows)
    assert (
        report._family_verdict("couples_both_work", people, weights) == "not measured"
    )


def test_each_couple_counts_once_in_each_family_size(split, monkeypatch):
    rows, weights = _families("couples_both_work", -21)
    people, _ = _who_groups(rows)
    share = report._share
    counts = []

    def record(counted, among, weights):
        counts.append(among.sum())
        return share(counted, among, weights)

    monkeypatch.setattr(report, "_share", record)
    assert report._family_verdict("couples_both_work", people, weights) == "pass"
    assert counts == [4, 2]


def test_r_and_the_mens_test_read_all_years_but_only_ages_25_to_49(split):
    for mark, gap in (("R", -18.5), ("men_large_families", -8.9)):
        rows, weights = _families(mark, gap)
        for row in rows:
            row["year"] = 2020
        people, _ = _who_groups(rows)
        assert report._family_verdict(mark, people, weights) == "pass"
        for edge, outside in ((25, 24), (49, 50)):
            changed = [
                row | {"age": outside, "group": 0} if row["age"] == edge else row
                for row in rows
            ]
            people, _ = _who_groups(changed)
            assert report._family_verdict(mark, people, weights) == "not measured"


def test_the_old_rule_never_reads_the_three_family_marks(with_controls, monkeypatch):
    assert report.who_columns() == report.WHO_COLUMNS
    assert "first_job_group" not in report.who_columns()

    def forbidden(*args):
        pytest.fail("The old rule must never read a family verdict")

    monkeypatch.setattr(report, "_family_verdict", forbidden)
    for private in (True, False):
        found = report.jobs_report(**with_controls | {"internal": private})
        assert not set(FAMILY).intersection(found["marks"])
    with pytest.raises(ValueError, match="require the split rule"):
        report.mothers_aims(**_aim_inputs(with_controls))


@pytest.mark.parametrize("private", [False, True])
def test_only_the_verdict_survives_even_in_the_full_report(
    monkeypatch, capsys, caplog, private
):
    with_controls = _split_draws(monkeypatch, controls=True)
    seen = []
    original = report._family_verdict
    with_controls["calibrated"] *= 2.25

    def record(mark, people, weights):
        seen.append(mark)
        assert np.array_equal(weights, with_controls["calibrated"])
        return original(mark, people, weights)

    monkeypatch.setattr(report, "_family_verdict", record)
    found = report.jobs_report(**with_controls | {"internal": private})
    assert seen == list(FAMILY)
    for name in FAMILY:
        mark = found["marks"][name]
        assert mark["runs"] == {"main": {"verdict": "not measured", "lines": []}}
        assert mark == {**report.WHO_MARKS[name], "runs": mark["runs"]}
        assert not _figures(mark)
        assert set(mark) <= {*report._MARK, "runs"}
        assert name not in found["against_chance"]["marks"]
        assert name not in found["against_random"]["marks"]
    note = found["marks"]["couples_both_work"]["note"]
    assert "women's side" in note and "Exactly two adults" in note
    assert "other type of household" in note
    assert capsys.readouterr() == ("", "") and not caplog.records


def _one_child_homes():
    """One age band keeps the first draw in one job cell in both controls."""
    return self_on.tables(
        [
            [{**answer, "age": 37}, {**answer, "age": 37, "sex": "male"}, {"age": age}]
            for age in (5, 12)
            for answer in self_on.ANSWERS
        ]
    )


def _split_draws(monkeypatch, *, controls=False, country=None):
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", True)
    # These people were really drawn, so the report's own repeats must fit them.
    for name, check in REPEATS.items():
        monkeypatch.setattr(report, name, check)
    graph = {"nodes": [*builder.jobs_nodes(True, "who"), *builder.self_nodes("who")]}
    if country is None:
        country = _one_child_homes if controls else self_on.family_country
    made = country()
    receipts = self_on.who_works(graph, made)
    _finish(made)
    tables = {}
    if controls:
        for run in RUNS[1:]:
            other = country()
            nodes = [*builder.jobs_nodes(True, "who", run), *builder.self_nodes("who")]
            self_on.who_works({"nodes": nodes}, other)
            tables[run] = _finish(other)["person"]
    weights = np.ones(len(made["person"]))
    return {
        **made,
        "starting": weights,
        "calibrated": weights.copy(),
        "rates": _split_rates(graph),
        "controls": tables or None,
        "annual_factor": "224.1",
        "state": "who",
        **{key: receipts[name] for key, name in DRAWS.items()},
    }


def _split_rates(graph):
    rates = {}
    for name in DRAWS.values():
        for cell in _assignment(graph, name)["cells"]:
            rate = self_on.RATES.get(cell["name"], self_on.RATES[name])
            rates.update(dict.fromkeys(cell["numerator"], 1_000 * rate))
            rates.update(dict.fromkeys(cell["denominator"], 1_000))
    return rates


def test_income_jobs_withhold_breakdowns_in_every_run(monkeypatch, capsys):
    given = _split_draws(monkeypatch, controls=True)
    given["state"] = builder.SELF_INCOME
    for table in (given["person"], *given["controls"].values()):
        for cents, (_, amount) in zip(
            builder.PROFIT_CENTS, (builder.NONFARM, builder.FARM), strict=True
        ):
            table[cents] = (100 * table[amount]).astype("int64")
        side = table[JOB] & table[list(builder.PROFIT_CENTS)].ne(0).any(axis=1)
        table[builder.SIDE_WORK_FLAG] = side
        table[builder.NET_INCOME] = np.where(
            side | table[builder.MAIN_WORK_FLAG], 5000.0, 0.0
        )
        table[builder.NET_CONTRIBUTION] = 0.0
        table[builder.GROSS_INCOME] = table[builder.NET_INCOME]
    for private in (False, True):
        found = report.jobs_report(**given, internal=private)
        self_on.assert_income_disclosure(found)
        assert found["state"] == "income"
        by_run = found["marks"]["I"]["runs"]
        assert set(by_run) == set(RUNS)
        for run in by_run.values():
            assert "verdict" in run and not run["lines"]
    assert not capsys.readouterr().out


def test_the_split_rule_refuses_a_table_under_another_runs_name(monkeypatch):
    given = _split_draws(monkeypatch, controls=True)
    report.jobs_report(**given)
    tables = given["controls"]
    chance = {"controls": tables | {"merged_classes": tables["random_in_cell"]}}
    with pytest.raises(ValueError, match="merged_classes table has another us_work"):
        report.jobs_report(**given | chance)
    for table in tables.values():
        with pytest.raises(ValueError, match="main table has another us_work_class"):
            report.jobs_report(**given | {"person": table, "controls": None})
        with pytest.raises(ValueError, match="main table has another us_work_class"):
            report.jobs_report(**given | {"person": table})


def test_the_report_uses_the_split_draws_and_refuses_a_mix(monkeypatch):
    given = _split_draws(monkeypatch)
    assert report.who_columns() == (*report.WHO_COLUMNS, "first_job_group")
    for private in (True, False):
        found = report.jobs_report(**given, internal=private)
        assert list(found["marks"]) == list(report.WHO_MARKS)
        assert found["marks"]["R"]["kind"] == "aim"
        assert {name: found["marks"][name]["if_it_misses"] for name in FAMILY} == {
            "R": "Stop. Limit claims about large families",
            "couples_both_work": "No figure by number of earners in a home",
            "men_large_families": "No figure on fathers by number of children",
        }
        assert found["marks"]["A_main_work"]["label"] == (
            "People whose main work is self-employment in each of the 93 cells"
        )
        assert all(found["marks"][name]["kind"] == "test" for name in FAMILY[1:])
        if private:
            assert set(found) == {
                "notice",
                "state",
                "marks",
                "against_chance",
                "against_random",
                "order",
                "first_class",
                "aimed_at",
                "cells",
                "first_draw_cells",
                "main_work_cells",
                "groups",
                "limits_of_the_count",
            }
            assert set(found["groups"]) == {
                "us_pay_without_a_belgian_job",
                "loss_and_not_barred",
                "pay",
            }
        assert len(_main(found, "A_first_draw")["lines"]) == 36
        assert len(_main(found, "A_main_work")["lines"]) == 93
        for name, gap, limit in (
            ("R", "-18.5", "9.2"),
            ("couples_both_work", "-21.0", "10.5"),
            ("men_large_families", "-8.9", "4.45"),
        ):
            mark = found["marks"][name]
            assert mark["unit"] == "verdict only"
            assert gap in mark["passes_if"] and limit in mark["passes_if"]
            assert mark == {**report.WHO_MARKS[name], "runs": mark["runs"]}
            row = _main(found, name)
            assert row in (
                {"verdict": "pass", "lines": []},
                {"verdict": "miss", "lines": []},
            )
            assert not _figures(found["marks"][name])
    person = given["person"]
    with pytest.raises(ValueError, match="main table has no .*first_job_group"):
        report.jobs_report(**given | {"person": person.drop(columns="first_job_group")})
    for column in ("first_job_group", "women_household_group"):
        changed = person.copy()
        changed.loc[0, column] = 0
        with pytest.raises(ValueError, match=column):
            report.jobs_report(**given | {"person": changed})
    old = builder.women_residents_name("BE1", "lone_mothers", "25_29")
    with pytest.raises(ValueError, match="from another rule"):
        report.jobs_report(**given | {"rates": given["rates"] | {old: 100}})
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", False)
    with pytest.raises(ValueError, match="from another rule"):
        report.jobs_report(**given)


def _aim_inputs(given):
    return {
        key: given[key]
        for key in ("person", "household", "starting", "calibrated", "rates")
    }


def test_the_prebuild_check_stops_without_reading_either_test(
    monkeypatch, capsys, caplog
):
    given = _split_draws(monkeypatch)
    selected = _aim_inputs(given)
    selected["person"] = given["person"].drop(
        columns=[
            FIRST,
            JOB,
            MAIN,
            "partner_person_id",
            "women_household_group",
            "first_job_group",
        ]
    )
    seen = []
    original = report._family_verdict

    def record(mark, people, weights):
        seen.append(mark)
        return original(mark, people, weights)

    monkeypatch.setattr(report, "_family_verdict", record)
    with pytest.raises(ValueError, match="Stop before the build") as error:
        report.mothers_aims(**selected)
    assert seen == ["R"]
    assert (
        str(error.value)
        == "Stop before the build. Mothers' aims {'P': 'pass', 'P20': 'pass', 'R': 'miss'}."
    )
    seen.clear()
    for row in builder.job_cells():
        if row["name"] == "be2__female__25_29":
            selected["rates"].update(dict.fromkeys(row["numerator"], 1))
    with pytest.raises(ValueError) as error:
        report.mothers_aims(**selected)
    assert (
        str(error.value)
        == "jobs, be2__female__25_29: shortage of jobs for first-draw winners"
    )
    assert not seen and capsys.readouterr() == ("", "") and not caplog.records


def test_preflight_refuses_a_zero_starting_weight_before_drawing(monkeypatch):
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", True)
    given = _preflight_homes(True)
    given["starting"][0] = 0

    def forbidden(*args):
        pytest.fail("A zero starting weight must stop the first draw")

    monkeypatch.setattr(report, "_draw_all", forbidden)
    with pytest.raises(ValueError, match="Every starting weight must be above zero"):
        report.mothers_aims(**given)


def test_preflight_ignores_groups_from_a_previous_draw(monkeypatch):
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", False)
    made = self_on.family_country()
    graph = {"nodes": [*builder.jobs_nodes(True, "who"), *builder.self_nodes("who")]}
    self_on.who_works(graph, made)
    old = _finish(made)["person"]
    assert set(old["women_household_group"]) == {0, 1, 2, 3}
    assert "first_job_group" not in old

    monkeypatch.setattr(generator, "SPLIT_MOTHERS", True)
    household = made["household"]
    home = report._homes(old, household)

    def inputs(table):
        people = report._people(table, "main")
        report._draw_inputs(people, table, household, home, "main", before_build=True)
        return people

    fresh = inputs(old.drop(columns="women_household_group"))
    assert (fresh.first_cell >= 0).any()
    assert (fresh.group != old["women_household_group"].to_numpy()).any()
    for stale in (old, old.assign(first_job_group=0)):
        previous = inputs(stale)
        np.testing.assert_array_equal(previous.first_cell, fresh.first_cell)
        np.testing.assert_array_equal(previous.main_cell, fresh.main_cell)


def test_a_shortage_is_by_weight_even_when_there_is_only_one_winner(split):
    cell = np.array([0, 0, 0, 0])
    first = np.array([True, False, False, False])
    declared = SimpleNamespace(rates=[0.5], names=["be2__female__30_34"])
    enough = np.array([3.0, 1.0, 1.0, 1.0])
    order = np.arange(4)
    assert not list(report._job_shortages(cell, declared, enough, first, order))
    short = np.array([3.001, 1.0, 1.0, 1.0])
    assert not list(report._job_shortages(cell, declared, short, first, order))
    declared.rates[0] = 0.25
    assert list(report._job_shortages(cell, declared, short, first, order)) == [
        "jobs, be2__female__30_34: shortage of jobs for first-draw winners"
    ]


def test_the_last_winners_weight_depends_on_the_second_stream(split):
    weights = np.array([3.0, 1.0, 2.0])
    first = np.array([True, True, False])
    cell = np.zeros(3, dtype=int)
    declared = SimpleNamespace(rates=[0.55], names=["be2__female__35_39"])
    # At 3.3 wanted, the first three units alone fit better than four.
    short = report._job_shortages
    assert list(short(cell, declared, weights, first, np.array([0, 2, 1])))
    assert not list(short(cell, declared, weights, first, np.array([1, 2, 0])))


@pytest.mark.parametrize("split_rule", [False, True])
@pytest.mark.parametrize(("winners", "rate"), [(29, 0.29), (30, 0.297)])
def test_rounding_keeps_every_winner(monkeypatch, split_rule, winners, rate):
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", split_rule)
    cell = np.zeros(100, dtype=int)
    people = SimpleNamespace(
        seeds=(np.arange(100) + 0.5) / 100,
        ids=np.arange(1, 101),
        age=np.full(100, 37),
        original=np.ones(100, dtype=int),
        us_pay=np.ones(100, dtype=bool),
        us_profit=np.zeros(100, dtype=bool),
        employed=np.ones(100, dtype=bool),
        student=np.zeros(100, dtype=bool),
        first_cell=cell,
        job_cell=cell,
        main_cell=cell,
    )
    declared = {
        draw: SimpleNamespace(names=["cell"], rates=[value])
        for draw, value in (("first", winners / 100), ("jobs", rate), ("main", 0))
    }
    found = report._draw_all(people, declared, np.ones(100))
    assert not found.refused and found.first.sum() == winners
    np.testing.assert_array_equal(found.job, found.first)


def test_finished_report_names_a_shortage_before_checking_receipts(monkeypatch):
    given = _split_draws(monkeypatch)
    name = "be2__female__25_29"
    cell = next(item for item in builder.job_cells() if item["name"] == name)
    given["rates"].update(dict.fromkeys(cell["numerator"], 1))
    person = given["person"]
    lost = (
        person[FIRST]
        & (person["region_nuts1"] == "BE2")
        & person["age"].between(25, 29)
    )
    assert lost.any()
    person.loc[lost, JOB] = False
    person.loc[lost, "employment_income"] = 0.0
    with pytest.raises(ValueError, match=f"jobs, {name}: shortage") as error:
        report.jobs_report(**given)
    assert "fault" not in str(error.value)


@pytest.mark.parametrize("run", RUNS)
def test_a_lost_winner_names_the_fault_in_every_run(monkeypatch, run):
    given = _split_draws(monkeypatch, controls=True)
    table = given["person"] if run == "main" else given["controls"][run]
    # Only the main run has a receipt. Unchosen people in a later class
    # are no shortage for a winner of the first draw.
    cell = next(
        row for row in given["receipt"]["cells"] if row["cell"] == "be2__female__35_39"
    )
    assert any(
        item["class"] > 1 and item["available"] > item["taken"]
        for item in cell["classes"]
    )
    _a_winner_without_a_job({"person": table})
    assert (table[FIRST] & ~table[JOB]).sum() == 1
    with pytest.raises(ValueError, match="be2__female__35_39: fault"):
        report.jobs_report(**given)


@pytest.mark.parametrize("run", RUNS[1:])
def test_a_shortage_in_one_control_stops_the_report(monkeypatch, run):
    # Five jobs for twenty women. The first draw normally has four winners.
    monkeypatch.setitem(self_on.RATES, "be2__female__35_39", 0.25)
    given = _split_draws(monkeypatch, controls=True)
    for table in [given["person"], *given["controls"].values()]:
        assert table[FIRST].sum() == 4
        assert (table[JOB] & (table["sex"] == "female")).sum() == 5
    control = given["controls"][run]
    extra = (control["first_job_group"] != 0) & ~control[FIRST] & ~control[MAIN]
    control.loc[control.index[extra][:2], FIRST] = True
    assert control[FIRST].sum() == 6
    with pytest.raises(ValueError) as error:
        report.jobs_report(**given)
    assert str(error.value) == (
        "jobs, be2__female__35_39: shortage of jobs for first-draw winners"
    )


@pytest.mark.parametrize("private", [False, True])
def test_family_figures_never_reach_another_output(
    monkeypatch, capsys, caplog, private
):
    given = _split_draws(monkeypatch)
    before = json.dumps(report.jobs_report(**given, internal=private))
    # Give the two shares unmistakable digits. A leak anywhere in the JSON,
    # in text or in a comparison outside the mark, would show them.
    large, two = 31.1234567, 97.7654321
    original = report._family_verdict
    seen = []

    def measure(mark, people, weights):
        with monkeypatch.context() as patch:
            values = iter((large, two))
            patch.setattr(report, "_share", lambda *_: next(values))
            verdict = original(mark, people, weights)
            assert next(values, None) is None
        seen.append(mark)
        return verdict

    monkeypatch.setattr(report, "_family_verdict", measure)
    found = report.jobs_report(**given, internal=private)
    assert seen == list(FAMILY)
    output = json.dumps(found)
    figures = [large, two, large - two]
    for name, (published, limit) in report.FAMILY_LIMITS.items():
        verdict = "pass" if abs(large - two - published) <= limit else "miss"
        assert found["marks"][name] == {
            **report.WHO_MARKS[name],
            "runs": {"main": {"verdict": verdict, "lines": []}},
        }
        figures.append(abs(large - two - published))

    # Compare whole numbers as tokens so a few matching digits of a different
    # figure, such as a cell's rate, cannot look like a disclosure.
    def numbers(text):
        return Counter(re.findall(r"-?\d+(?:\.\d+)?", text))

    # A rounded number may already occur in another mark or a cell name.
    added = numbers(output) - numbers(before)
    for figure in figures:
        assert str(figure) not in output
        for places in (0, 1, 2):
            assert f"{figure:.{places}f}" not in added
            assert str(round(figure, places)) not in added
    assert capsys.readouterr() == ("", "") and not caplog.records


def _weighted_family_draws(monkeypatch):
    """Ten couples per family size. Four jobs and one main worker of each sex."""
    homes, weights, works = [], [], []
    paid, own = {"pay": 20_000}, {"nonfarm": 900}
    # Both work in the first two homes, only the woman in the next three,
    # only the man in the next three, and neither in the last two.
    for size, both, woman, man, neither in (
        (0, 1, 1, 1, 1),
        (1, 1, 1, 1, 1),
        (2, 1311, 694, 489, 1899),
        (3, 3401, 421, 205, 680),
    ):
        for weight, her, him in (
            (both, paid, paid),
            (both, paid, paid),
            (woman, paid, {}),
            (woman, paid, {}),
            (woman, own, {}),
            (man, {}, paid),
            (man, {}, paid),
            (man, {}, own),
            (neither, {}, {}),
            (neither, {}, {}),
        ):
            home = [
                {"age": 37, **her},
                {"age": 37, "sex": "male", **him},
                *[{"age": 12 if size == 1 else 5}] * size,
            ]
            homes.append(home)
            weights.extend([weight] * len(home))
            works.extend([bool(her), bool(him), *[False] * size])
    monkeypatch.setitem(self_on.RATES, "be.jobs.choose", 0.4)
    given = _split_draws(
        monkeypatch, controls=True, country=lambda: self_on.tables(homes)
    )
    person = given["person"]
    np.testing.assert_array_equal(person[JOB] | person[MAIN], works)
    given["calibrated"] = np.array(weights, dtype=float)
    return given


def _check_split_lines(found, given):
    worst = [
        f"{what}, {when} weights"
        for when in ("starting", "calibrated")
        for what in ("overall", "highest cell")
    ]
    fathers = ["with_a_child_less_without", "with_a_child", "without_a_child"]
    expected = {
        "A": [row["cell"] for row in given["receipt"]["cells"]],
        "A_first_draw": [row["cell"] for row in given["first_receipt"]["cells"]],
        "A_main_work": [row["cell"] for row in given["main_work_receipt"]["cells"]],
        "B": ["country", "be1", "be2", "be3", "male", "female"],
        "C": [*AGES, "65_and_over"],
        "D": worst,
        "D_self": worst,
        "E": [
            "a Belgian job and main self-employment",
            "a Belgian job and an unemployment benefit",
            "main self-employment and an unemployment benefit",
            "both unemployment benefits",
        ],
        "F": [],
        "SELF": ["18_and_over"],
        "G": ["lone_less_partnered", "lone", "partnered"],
        "P": ["youngest_0_to_5_less_12_to_17", "youngest_0_to_5", "youngest_12_to_17"],
        "P20": ["mean_distance"],
        "Q": fathers,
        "T": fathers,
        "H": ["18_to_59"],
        "I": ["male", "female"],
        "J": ["under_30", "30_to_49", "50_to_64"],
        "side_people": ["all_ages"],
        **dict.fromkeys(FAMILY, []),
    }
    assert found["marks"].keys() == expected.keys()
    for name, mark in found["marks"].items():
        assert set(mark["runs"]) == ({"main"} if name in FAMILY else set(RUNS))
        for run, row in mark["runs"].items():
            names = expected[name]
            if (name in ("D", "D_self") and run == "random_in_cell") or (
                name == "P20" and run != "main"
            ):
                names = []
            assert [line["name"] for line in row["lines"]] == names, (name, run)
            if "at_starting_weights" in row:
                assert set(row["at_starting_weights"]) == set(names)


def _check_split_blocks(found, private):
    assert found["limits_of_the_count"] == [
        "ONSS's employees don't include people who work across the border, staff of "
        "international bodies or students with a student contract. Employees with an "
        "unknown address are left out too.",
        "Residents are counted on 1 January 2025 and employees over the year.",
        "Whose main work is self-employment is a Belgian draw. It says nothing about what "
        "they earn, and the rules get no self-employment.",
        "The twenty sets repeat the three draws of work. A set in which the graph would "
        "refuse one of them doesn't count, and then P20 isn't measured. The unemployment "
        "draws aren't repeated.",
    ]
    chance = found["against_chance"]
    random = found["against_random"]
    comparison = {"label", "verdict", "marks"}
    assert set(random) == comparison
    assert set(random["marks"]) == {"I", "J"}
    assert set(chance["marks"]) == {"P", "Q", "T"}
    if not private:
        assert set(found) == {
            "notice",
            "state",
            "marks",
            "against_chance",
            "against_random",
            "aimed_at",
            "limits_of_the_count",
        }
        assert set(chance) == comparison
        for block in (chance, random):
            assert all(set(row) == {"verdict"} for row in block["marks"].values())
        return

    assert set(chance) == comparison | {"twenty_sets"}
    choices = {"rule", "everybody_without_a_job", "eligible_classes"}
    for row in chance["marks"].values():
        assert set(row) == choices | {"verdict"}
    twenty = chance["twenty_sets"]
    assert set(twenty) == {"label", "sets_that_the_graph_refuses", "marks"}
    assert twenty["sets_that_the_graph_refuses"] == {}
    assert set(twenty["marks"]) == {"P", "Q", "T"}
    for row in twenty["marks"].values():
        assert set(row) == choices | {
            "sets_that_pass",
            "sets_closer_than_everybody_without_a_job",
            "sets_closer_than_eligible_classes",
        }
    groups = found["groups"]
    assert set(groups) == {"us_pay_without_a_belgian_job", "loss_and_not_barred", "pay"}
    assert set(groups["us_pay_without_a_belgian_job"]) == {
        "label",
        "people",
        "with_main_work",
        "note",
    }
    assert set(groups["loss_and_not_barred"]) == {"label", "people"}
    assert set(groups["pay"]) == {"label", "mean_by_region", "total"}
    assert set(groups["pay"]["mean_by_region"]) == {"BE1", "BE2", "BE3"}
    for block in ("cells", "first_draw_cells", "main_work_cells"):
        for row in found[block]:
            assert set(row) == {"cell", "rate", "wanted", "got", "classes"}
            for item in row["classes"]:
                assert set(item) == {"class", "available", "taken"}


@pytest.mark.parametrize("private", [False, True])
def test_no_family_share_or_gap_is_disclosed_anywhere(
    monkeypatch, capfd, caplog, private
):
    given = _weighted_family_draws(monkeypatch)
    found = report.jobs_report(**given, internal=private)
    out, err = capfd.readouterr()
    # The two-child homes weigh 2*1311 + 3*694 + 3*489 + 2*1899 = 9969.
    # The three-child homes weigh 2*3401 + 3*421 + 3*205 + 2*680 = 10040.
    # Both partners work in the first two homes. Add the three homes with
    # one earner of the relevant sex for each individual share.
    figures = set()
    for name, large, two, target in (
        ("R", 100 * 8065 / 10040, 100 * 4704 / 9969, -18.5),
        (
            "couples_both_work",
            100 * 6802 / 10040,
            100 * 2622 / 9969,
            100 * (874 / 1442 - 3097 / 3794),
        ),
        ("men_large_families", 100 * 7417 / 10040, 100 * 4089 / 9969, -8.9),
    ):
        gap = large - two
        assert _main(found, name) == {"verdict": "miss", "lines": []}
        for value in (large, two, gap, abs(gap - target)):
            figures.add(value)
            figures.update(round(value, places) for places in (0, 1, 2))

    # Match whole numbers in keys, values, text and anything printed, including
    # alternate spellings such as 33, 33.0 and 33.00.
    output = "\n".join((json.dumps(found), out, err, caplog.text))
    tokens = re.findall(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", output)
    numbers = sorted({float(token) for token in tokens})
    for figure in figures:
        assert pytest.approx(figure, abs=1e-10) not in numbers
    assert not out and not err and not caplog.records
    _check_split_lines(found, given)
    _check_split_blocks(found, private)


def test_the_prebuild_check_passes_or_stops_on_the_three_aims(monkeypatch):
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", True)
    made = self_on.family_country()
    graph = {"nodes": builder.jobs_nodes(True, "who")}
    self_on.who_works(graph, made, stop="be.jobs.choose_women")
    weights = np.ones(len(made["person"]))
    first = {
        "lone_under_6": 0.4,
        "lone_6_plus": 0.4,
        "under_6_one_two": 0.5,
        "under_6_three_plus": 0.3,
        "other_6_plus": 0.6,
        "women_without_children": 0.5,
    }

    def check(first, second):
        rates = {}
        for name, cells in (
            ("be.jobs.choose_women", builder.women_job_cells()),
            ("be.jobs.choose", builder.job_cells()),
            ("be.self.choose", builder.main_work_cells()),
        ):
            for cell in cells:
                rate = self_on.RATES.get(cell["name"], self_on.RATES[name])
                if name == "be.jobs.choose_women":
                    (rate,) = (r for part, r in first.items() if part in cell["name"])
                elif name == "be.jobs.choose" and "female" in cell["name"]:
                    rate = min(rate, second)
                rates.update(dict.fromkeys(cell["numerator"], 1_000 * rate))
                rates.update(dict.fromkeys(cell["denominator"], 1_000))
        return report.mothers_aims(
            **made, rates=rates, starting=weights, calibrated=weights
        )

    assert check(first, 0.45) == {"P": "pass", "P20": "pass", "R": "pass"}
    # Far too few mothers of a small child get a job.
    low = {"lone_under_6": 0.2, "under_6_one_two": 0.3}
    with pytest.raises(ValueError, match="Stop before the build") as stopped:
        check(first | low, 0.3833)
    assert "'P': 'miss'" in str(stopped.value)
    assert not any(digit in str(stopped.value) for digit in "13456789")


def _preflight_homes(teenager, young_three=45):
    # One working mother in each pair of homes. The second age group has
    # nine more workers per hundred at each family size.
    homes, weights = [], []
    for size, young, older in ((2, 63, 72), (3, young_three, young_three + 9)):
        for age, share in ((2, young), (12 if teenager else 11, older)):
            for weight in (share, 100 - share):
                home = [{"age": 35}, *[{"age": age}] * size]
                homes.append(home)
                weights.extend([weight] * len(home))
    made = self_on.tables(homes)
    graph = {"nodes": [*builder.jobs_nodes(True, "who"), *builder.self_nodes("who")]}
    self_on.who_works(graph, made, stop="be.jobs.choose_women")
    home = made["person"]["person_household_id"].to_numpy()
    return {
        **made,
        "rates": _split_rates(graph),
        "starting": home.astype(float),
        "calibrated": np.array(weights, dtype=float),
    }


@pytest.mark.parametrize("extra", [0, 0.00001])
def test_preflight_stops_for_p_alone_just_above_its_limit(split, monkeypatch, extra):
    given = _preflight_homes(True, young_three=45.5 - extra)
    home = given["person"]["person_household_id"].to_numpy()

    def draw(people, declared, weights, tag):
        works = (people.age == 35) & (home % 2 == 1)
        if not tag:
            # Only on the main stream, swap the two mothers of three young
            # children. P moves by (54.5 + extra - 45.5 + extra) / 2 points.
            works ^= (people.age == 35) & np.isin(home, [5, 6])
        own = works & np.isin(home, [3, 5, 6])
        return SimpleNamespace(refused=[], job=works & ~own, rule=own)

    monkeypatch.setattr(report, "_draw_all", draw)
    if not extra:
        assert report.mothers_aims(**given) == {"P": "pass", "P20": "pass", "R": "pass"}
    else:
        with pytest.raises(ValueError) as error:
            report.mothers_aims(**given)
        assert str(error.value) == (
            "Stop before the build. Mothers' aims {'P': 'miss', 'P20': 'pass', 'R': 'pass'}."
        )


@pytest.mark.parametrize("teenager", [True, False])
@pytest.mark.parametrize("with_main_work", [False, True])
def test_preflight_stops_for_p20_alone_or_an_unmeasured_aim(
    split, monkeypatch, teenager, with_main_work
):
    # At calibrated weights the gaps are -9 for P and -18 for R.
    given = _preflight_homes(teenager)
    home = given["person"]["person_household_id"].to_numpy()
    starting, calibrated = given["starting"], given["calibrated"]
    tags, measured = [], []
    distance, family = report._distance, report._family_verdict

    def draw(people, declared, weights, tag):
        np.testing.assert_array_equal(weights, starting)
        tags.append(tag)
        job = (people.age == 35) & (home % 2 == 1)
        if tag in report.SETS[10:]:
            # P misses by 13 points in ten sets. Their mean distance is 6.5.
            # R would miss too if read on the last set instead of the main one.
            job ^= (people.age == 35) & (home <= 2)
        # One self-employed mother in each P group and at each family size.
        own = job & np.isin(home, [3, 5]) if with_main_work else np.zeros_like(job)
        return SimpleNamespace(refused=[], job=job & ~own, rule=own)

    def measure(mark, job, main, groups, weights):
        np.testing.assert_array_equal(weights, calibrated)
        measured.append(mark)
        return distance(mark, job, main, groups, weights)

    def aim(mark, people, weights):
        np.testing.assert_array_equal(weights, calibrated)
        assert mark == "R"
        np.testing.assert_array_equal(
            people.works, (people.age == 35) & (home % 2 == 1)
        )
        return family(mark, people, weights)

    monkeypatch.setattr(report, "_draw_all", draw)
    monkeypatch.setattr(report, "_distance", measure)
    monkeypatch.setattr(report, "_family_verdict", aim)
    with pytest.raises(ValueError, match="Stop before the build") as error:
        report.mothers_aims(**given)
    assert tags == ["", *report.SETS] and measured == ["P"] * 21
    expected = {
        "P": "pass" if teenager else "not measured",
        "P20": "miss" if teenager else "not measured",
        "R": "pass",
    }
    assert str(error.value) == f"Stop before the build. Mothers' aims {expected}."
