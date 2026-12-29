"""The report on Belgium's unemployment step, on a few made-up people.

``_people`` builds a population that hits every published figure exactly: the six cells
of residents, ONEM's areas, ages and types of household. Each test then moves one thing,
so its share or its count can be worked out by hand. No row here is a surveyed person.
"""

from __future__ import annotations

import json
from itertools import product

import numpy as np
import pandas as pd
import pytest

from tools import report_be_unemployment as report

SEEKER = "receives_unemployment_benefit_as_jobseeker"
OTHER = "receives_unemployment_benefit_other"
FINAL = "receives_unemployment_benefit"
#: The published figures, typed by hand: residents of 18 to 64 and jobseekers.
RESIDENTS = {
    ("BE1", "male"): 409_193,
    ("BE1", "female"): 412_811,
    ("BE2", "male"): 2_042_553,
    ("BE2", "female"): 2_014_794,
    ("BE3", "male"): 1_111_407,
    ("BE3", "female"): 1_108_708,
}
JOBSEEKERS = {"BE1": 61_303.00, "BE2": 105_917.33, "BE3": 120_856.91}
GERMAN = 1_320.83
MEN = 151_597.83 / 263_193.50
OTHERS = 38_717
#: The same people after the fit, less the 0.24 that ONEM's rounding leaves over.
FITTED_OTHERS = 326_794 - sum(JOBSEEKERS.values())
AGES = {
    20: 21_304.33 / 288_077.25,
    55: (93_545.83 - 35_731.08) / 288_077.25,
    62: 35_731.08 / 288_077.25,
}
AGES[30] = 1 - sum(AGES.values())
ALONE = 81_312.00 / 288_068.91
MARKS = [
    *("jobseekers_brussels", "jobseekers_flanders", "jobseekers_wallonia"),
    *("everybody_paid", "under_25", "60_and_over", "50_and_over", "living_alone"),
    *("two_flags", "job_and_flag", "pension_and_flag"),
    *(f"cell_{region}_{sex}" for region in ("be1", "be2", "be3") for sex in ("male",)),
    *(f"cell_{region}_female" for region in ("be1", "be2", "be3")),
    "cell_others",
]


def _people(*, ages=None, alone=0.0, regions=None, others=1.0, copies=1, workers=20):
    """Everybody, with both weights. The arguments move the weights after the fit.

    ``ages`` moves points between age groups, ``alone`` adds to the share who live alone,
    ``regions`` and ``others`` multiply counts. ``copies`` splits each household.
    """
    shares = {age: AGES[age] + (ages or {}).get(age, 0) for age in AGES}
    rows, home = [], 0

    def add(before, after, *members):
        nonlocal home
        for _ in range(copies):
            home += 1
            for member in members:
                rows.append(
                    {
                        "person_household_id": home,
                        "labour_force_status": "unemployed",
                        "weeks_looking_for_work": 0,
                        "usual_weekly_hours": 0.0,
                        "enrolled_full_time": False,
                        "has_belgian_job": False,
                        "unemployment_pool_group": 4,
                        SEEKER: False,
                        OTHER: False,
                        "has_us_nonfarm_profit": False,
                        "has_us_farm_profit": False,
                        "weight_before": before / copies,
                        "weight_after": after / copies,
                        **member,
                    }
                )

    for (region, sex), residents in RESIDENTS.items():
        place = {"region_nuts1": region, "sex": sex, "community_code": "french"}
        cell = JOBSEEKERS[region] * (MEN if sex == "male" else 1 - MEN)
        scale = (regions or {}).get(region, 1)
        for age, single in product(AGES, (True, False)):
            german = (GERMAN / JOBSEEKERS["BE3"]) if region == "BE3" else 0
            for community, part in (("french", 1 - german), ("german", german)):
                if not part:
                    continue
                own = ALONE if single else 1 - ALONE
                moved = own + (alone if single else -alone)
                seeker = {
                    **place,
                    "community_code": community,
                    "age": age,
                    "unemployment_pool_group": 3 if age < 25 else 2,
                    SEEKER: True,
                }
                child = {**place, "community_code": community, "age": 10}
                add(
                    cell * AGES[age] * own * part,
                    scale * cell * shares[age] * moved * part,
                    *([seeker] if single else [seeker, child]),
                )
        rest = residents - cell
        if (region, sex) == ("BE2", "female"):
            rest -= OTHERS
        worker = {
            **place,
            "age": 40,
            "labour_force_status": "employed",
            "usual_weekly_hours": 38.0,
            "has_belgian_job": True,
        }
        for _ in range(workers):
            add(rest / workers, rest / workers, worker)
    paid = {
        "region_nuts1": "BE2",
        "sex": "female",
        "community_code": "dutch",
        "age": 45,
        "labour_force_status": "disabled",
        "unemployment_pool_group": 2,
        OTHER: True,
    }
    add(OTHERS, others * FITTED_OTHERS, paid)
    person = pd.DataFrame(rows)
    person[FINAL] = person[SEEKER] | person[OTHER]
    return person.assign(person_id=np.arange(1, len(person) + 1))


def _report(person, internal=True):
    return report.unemployment_report(
        person, person["weight_before"], person["weight_after"], internal=internal
    )


def _missed(person):
    marks = _report(person)["marks"]
    return {name for name, mark in marks.items() if mark["passed"] is False}


def test_the_made_up_country_passes_every_mark():
    found = _report(_people())
    marks = found["marks"]
    assert sorted(marks) == sorted(MARKS)
    # The pension part waits for its column.
    waits = marks["pension_and_flag"]
    assert (waits["model"], waits["passed"]) == ("not measured", None)
    for name, mark in marks.items():
        assert {"model", "published", "limit", "passed"} <= mark.keys()
        assert mark["passed"] is (None if mark is waits else True), name
        assert "then" not in mark
        if mark is not waits:
            assert mark["distance"] == pytest.approx(0, abs=1e-5)
    limits = {name: marks[name]["limit"] for name in MARKS[:11]}
    assert list(limits.values()) == [5, 5, 5, 5, 2.5, 2.5, 5, 5, 0, 0, 0]
    shares = [marks[name]["published"] for name in MARKS[4:8]]
    assert [round(share, 2) for share in shares] == [7.40, 12.40, 32.47, 28.23]
    counts = [marks[name]["published"] for name in MARKS[:4]]
    assert counts == pytest.approx([61_303, 105_917.33, 120_856.91, 326_794])


def test_each_rate_comes_from_the_published_figures():
    rates = {name: rate for name, (rate, _) in report.cell_rates().items()}
    # The brief's table, in percent.
    assert {name: round(100 * rate, 2) for name, rate in rates.items()} == {
        "be1_male": 8.63,
        "be1_female": 6.30,
        "be2_male": 2.99,
        "be2_female": 2.23,
        "be3_male": 6.26,
        "be3_female": 4.62,
        "others": 0.55,
    }
    assert rates["others"] == pytest.approx(0.00545, abs=5e-6)
    # Every figure names its source, and no cell reads the figure of a test.
    for value, source, record_set in report.PUBLISHED.values():
        assert value > 0 and "2025" in source and "cy2025" in record_set
    used = {name for _, names in report.cell_rates().values() for name in names}
    assert not [name for name in used if "25" in name or "50" in name or "60" in name]


#: A mark, how to move its figure by a number of points or percent, and its limit.
MOVES = {
    "jobseekers_brussels": (lambda x: {"regions": {"BE1": 1 + x / 100}}, 5),
    "jobseekers_flanders": (lambda x: {"regions": {"BE2": 1 + x / 100}}, 5),
    "jobseekers_wallonia": (lambda x: {"regions": {"BE3": 1 + x / 100}}, 5),
    "everybody_paid": (lambda x: {"others": 1 + x / 100 * 326_794 / FITTED_OTHERS}, 5),
    "under_25": (lambda x: {"ages": {20: x / 100, 30: -x / 100}}, 2.5),
    "60_and_over": (lambda x: {"ages": {62: x / 100, 55: -x / 100}}, 2.5),
    "50_and_over": (lambda x: {"ages": {55: x / 100, 30: -x / 100}}, 5),
    "living_alone": (lambda x: {"alone": x / 100}, 5),
}


@pytest.mark.parametrize("name", MOVES)
@pytest.mark.parametrize("sign", [1, -1])
def test_a_mark_passes_on_its_limit_and_misses_beyond_it(name, sign):
    move, limit = MOVES[name]
    mark = _report(_people(**move(sign * limit)))["marks"][name]
    assert mark["distance"] == pytest.approx(limit)
    assert mark["passed"] is True
    assert _missed(_people(**move(sign * limit))) == set()
    beyond = _people(**move(sign * (limit + 0.01)))
    assert _missed(beyond) == {name}
    assert _report(beyond)["marks"][name]["then"]


def test_a_miss_says_what_follows():
    marks = _report(
        _people(
            regions={"BE1": 2}, others=10, alone=0.2, ages={20: 0.1, 62: 0.1, 30: -0.2}
        )
    )["marks"]
    assert marks["jobseekers_brussels"]["then"] == (
        "The next run also fits the regions. The rule stays."
    )
    assert marks["everybody_paid"]["then"] == "A fault in the fit."
    assert "no evidence for the rule" in marks["everybody_paid"]["note"]
    for name in ("under_25", "60_and_over", "50_and_over", "living_alone"):
        assert marks[name]["then"].startswith("The rule failed this test.")


@pytest.mark.parametrize(
    ("distance", "passes"), [(4.5, True), (4.5001, False), (0, True)]
)
def test_a_cell_may_miss_by_half_a_person(distance, passes):
    """Ten adults of weight 9 in one cell, one in each other cell, and a child."""
    rate = report.cell_rates()["be1_male"][0]
    row = _people().iloc[0].to_dict()
    adult = {**row, "sex": "male", "region_nuts1": "BE1", "age": 40}
    adult |= {SEEKER: False, FINAL: False, "unemployment_pool_group": 4}
    rows = [{**adult, "weight_before": 9.0} for _ in range(10)]
    # The first takes the benefit, with the weight that gives the distance.
    people = 81.0
    weight = (rate * people + distance) / (1 - rate)
    rows[0] |= {SEEKER: True, FINAL: True, "unemployment_pool_group": 2}
    rows[0]["weight_before"] = weight
    heaviest = max(weight, 9.0)
    rows.append({**adult, "age": 5, "weight_before": 100.0})
    for region, sex in list(RESIDENTS)[1:]:
        rows.append({**adult, "region_nuts1": region, "sex": sex, "weight_before": 9.0})
    person = pd.DataFrame(rows)
    ids = np.arange(len(person))
    person = person.assign(person_id=ids, person_household_id=ids)
    mark = _report(person)["marks"]["cell_be1_male"]
    assert mark["limit"] == heaviest / 2
    assert mark["distance"] == pytest.approx(distance)
    assert mark["passed"] is (distance <= heaviest / 2 + 1e-9)
    if weight <= 9:
        assert mark["passed"] is passes


def test_a_value_on_a_cells_limit_passes():
    def mark(model):
        return report._mark("", model, 100.0, 4.5, "", "stop", [])

    assert mark(104.5)["passed"] is mark(95.5)["passed"] is True
    assert mark(104.51)["passed"] is mark(95.49)["passed"] is False
    assert mark(95.49)["then"] == "stop" and "then" not in mark(95.5)


@pytest.mark.parametrize("cell", list(RESIDENTS))
def test_a_cell_without_its_recipients_misses(cell):
    person = _people(workers=100)
    region, sex = cell
    place = (person["region_nuts1"] == region) & (person["sex"] == sex)
    person.loc[place, SEEKER] = False
    person[FINAL] = person[SEEKER] | person[OTHER]
    marks = _report(person)["marks"]
    names = {f"cell_{region.lower()}_{sex}"}
    assert {name for name in marks if marks[name]["passed"] is False} & {
        name for name in marks if name.startswith("cell_")
    } == names
    assert marks[names.pop()]["then"] == "Stop: a code fault."


def test_the_national_cell_can_miss():
    person = _people()
    person.loc[person[OTHER], "person_household_id"] = 0
    person[OTHER] = False
    person[FINAL] = person[SEEKER]
    marks = _report(person)["marks"]
    # The heaviest worker of Flanders weighs about 100,000, so the limit is wide.
    assert marks["cell_others"]["model"] == 0
    assert marks["cell_others"]["distance"] == pytest.approx(38_717)
    lighter = _people(workers=100)
    lighter[OTHER] = False
    lighter[FINAL] = lighter[SEEKER]
    assert _report(lighter)["marks"]["cell_others"]["passed"] is False


def _first(person, column):
    return person.index[person[column]][0]


def test_nobody_may_have_two_flags_a_job_or_a_pension():
    person = _people()
    person.loc[_first(person, SEEKER), OTHER] = True
    marks = _report(person)["marks"]
    assert (marks["two_flags"]["model"], marks["two_flags"]["passed"]) == (1, False)
    for column in (SEEKER, OTHER):
        person = _people()
        person.loc[_first(person, column), "has_belgian_job"] = True
        mark = _report(person)["marks"]["job_and_flag"]
        assert (mark["model"], mark["passed"]) == (1, False)
        assert mark["then"] == "Stop: a code fault."
        # A weight of zero hides nobody.
        person["receives_legal_pension"] = False
        assert _report(person)["marks"]["pension_and_flag"]["passed"] is True
        person.loc[_first(person, column), "receives_legal_pension"] = True
        person.loc[_first(person, column), ["weight_before", "weight_after"]] = 0.0
        homes = person["person_household_id"]
        same = homes == homes[_first(person, column)]
        person.loc[same, ["weight_before", "weight_after"]] = 0.0
        mark = _report(person)["marks"]["pension_and_flag"]
        assert (mark["model"], mark["passed"]) == (1, False)


def test_the_tests_ignore_people_with_only_the_other_flag():
    """The other payments weigh nine times as much, and only one mark sees it."""
    base, heavy = (_report(_people(others=n))["marks"] for n in (1, 9))
    for name in MARKS[:3] + MARKS[4:8]:
        assert heavy[name]["model"] == base[name]["model"]
    assert heavy["everybody_paid"]["model"] - base["everybody_paid"]["model"] == (
        pytest.approx(8 * FITTED_OTHERS)
    )


def test_wallonia_includes_the_german_speaking_community():
    found = _report(_people())
    german = found["without_a_mark"]["german_speaking_community"]
    assert german["people"] == pytest.approx(1_320.83)
    assert german["published"] == 1_320.83
    model = found["marks"]["jobseekers_wallonia"]["model"]
    assert model == pytest.approx(119_536.08 + 1_320.83)


def test_a_couple_with_one_recipient_does_not_live_alone():
    person = _people()
    alone = person[SEEKER] & ~person["person_household_id"].duplicated(keep=False)
    first = person.index[alone][0]
    before = _report(person)["marks"]["living_alone"]["model"]
    partner = {
        **person.loc[first].to_dict(),
        "person_id": 0,
        SEEKER: False,
        FINAL: False,
        "unemployment_pool_group": 4,
    }
    person = pd.concat([person, pd.DataFrame([partner])], ignore_index=True)
    after = _report(person)["marks"]["living_alone"]["model"]
    lost = 100 * person.loc[first, "weight_after"] / 288_077.24
    assert before - after == pytest.approx(lost, rel=1e-4) and lost > 0.1
    # Two jobseekers in one home don't live alone either.
    person.loc[person.index[-1], [SEEKER, FINAL]] = True
    person.loc[person.index[-1], "unemployment_pool_group"] = 2
    assert _report(person)["marks"]["living_alone"]["model"] < before


def test_each_mark_reads_its_own_weights():
    """Before the fit for the cells, after it for everything else."""
    person = _people()
    twice = person.assign(weight_after=2 * person["weight_after"])
    marks = _report(twice)["marks"]
    assert marks["cell_be1_male"]["distance"] == pytest.approx(0, abs=1e-5)
    assert marks["jobseekers_brussels"]["model"] == pytest.approx(2 * 61_303)
    assert marks["everybody_paid"]["model"] == pytest.approx(2 * 326_794)
    twice = person.assign(weight_before=2 * person["weight_before"])
    found = _report(twice)
    assert found["marks"]["cell_be1_male"]["model"] == pytest.approx(
        2 * JOBSEEKERS["BE1"] * MEN
    )
    assert found["marks"]["jobseekers_brussels"]["model"] == pytest.approx(61_303)
    printed = found["without_a_mark"]["everybody_paid_before_calibration"]
    assert printed["people"] == pytest.approx(2 * 326_794)
    assert printed["published"] == 326_794


def test_the_figures_without_a_mark():
    person = _people()
    seekers = person.index[person[SEEKER] & (person["age"] == 30)]
    weight = person.loc[seekers, "weight_after"]
    one, two = seekers[:2]
    person.loc[one, "unemployment_pool_group"] = 1
    person.loc[one, "usual_weekly_hours"] = 20.0
    person.loc[one, "weeks_looking_for_work"] = 12
    person.loc[two, "unemployment_pool_group"] = 1
    person.loc[two, "usual_weekly_hours"] = 20.0
    person.loc[two, "weeks_looking_for_work"] = 13
    person.loc[two, "labour_force_status"] = "other_inactive"
    person.loc[one, "has_us_farm_profit"] = True
    person.loc[person[OTHER], "has_us_nonfarm_profit"] = True
    found = _report(person)
    printed = found["without_a_mark"]
    assert printed["jobseekers_by_code"]["1"]["people"] == pytest.approx(
        weight[one] + weight[two]
    )
    assert printed["looked_for_fewer_than_13_weeks"]["people"] == pytest.approx(
        weight[one]
    )
    assert printed["worked_part_of_the_year"]["percent"] == pytest.approx(
        100 * (weight[one] + weight[two]) / 288_077.24
    )
    statuses = printed["jobseekers_by_interview_status"]
    assert statuses["other_inactive"]["people"] == pytest.approx(weight[two])
    assert statuses["disabled"]["people"] == 0
    for name in ("disabled", "other_inactive", "employed"):
        assert "known weakness" in statuses[name]["label"]
    others = printed["others_by_interview_status"]
    assert others["disabled"]["people"] == pytest.approx(FITTED_OTHERS)
    assert printed["others_by_code"]["2"]["people"] == pytest.approx(FITTED_OTHERS)
    assert printed["with_us_self_employment_profit"]["people"] == pytest.approx(
        weight[one] + FITTED_OTHERS
    )
    together = printed["in_households_of_two_or_more"]
    assert together["percent"] == pytest.approx(100 * (1 - ALONE))
    assert {name: round(x, 1) for name, x in together["published"].items()} == {
        "heads_of_household": 25.6,
        "cohabitants": 46.2,
    }
    for sex in ("male", "female"):
        share = printed["living_alone_by_sex"][sex]["percent"]
        assert share == pytest.approx(100 * ALONE)
    young = printed["under_25_by_region"]
    assert [young[r]["published"] for r in RESIDENTS_REGIONS] == pytest.approx(
        [2_156.42, 7_519.67, 11_628.25]
    )
    assert young["BE1"]["people"] == pytest.approx(61_303 * AGES[20])
    # ONEM's share below one year isn't here, because nobody checked it.
    assert "37.6" not in json.dumps(found)

    cell = found["cells"]["be1_male"]
    for when in ("before", "after"):
        row = cell[when]
        assert row["people"] == pytest.approx(409_193)
        assert row["wanted"] == pytest.approx(cell["rate"] * 409_193)
        assert row["taken"] == pytest.approx(JOBSEEKERS["BE1"] * MEN)
        assert row["in_pool"] == pytest.approx(row["taken"])
        assert row["taken_over_pool"] == pytest.approx(1)
    # The second draw's pool is what the first one left.
    others = found["cells"]["others"]["before"]
    assert others["people"] == pytest.approx(7_099_466)
    assert others["in_pool"] == others["taken"] == pytest.approx(OTHERS)

    bare = person.drop(columns=["has_us_farm_profit", "has_us_nonfarm_profit"])
    row = _report(bare)["without_a_mark"]["with_us_self_employment_profit"]
    assert row["people"] == "not measured"


RESIDENTS_REGIONS = ("BE1", "BE2", "BE3")


def _set(column, value, place=0):
    def change(person):
        if isinstance(value, float | None) and column.startswith("receives"):
            person[column] = person[column].astype(object)
        person.loc[person.index[place], column] = value

    return change


def _grown_in(person, region, sex):
    place = (person["region_nuts1"] == region) & (person["sex"] == sex)
    return place & person["age"].between(18, 64)


def _no_weight(region, sex):
    """The homes of a cell's people keep their weight after calibration only."""

    def change(person):
        homes = person.loc[_grown_in(person, region, sex), "person_household_id"]
        person.loc[person["person_household_id"].isin(homes), "weight_before"] = 0.0

    return change


@pytest.mark.parametrize("cell", list(RESIDENTS))
def test_an_empty_cell_is_refused(cell):
    """With nobody in it, or with people who all weigh nothing before calibration."""
    region, sex = cell
    message = f"before calibration in cells .'{region.lower()}_{sex}'.\\."
    person = _people()
    _no_weight(region, sex)(person)
    with pytest.raises(ValueError, match=message):
        _report(person)
    person = _people()
    with pytest.raises(ValueError, match=message):
        _report(person[~_grown_in(person, region, sex)].reset_index(drop=True))


def test_a_country_without_weights_names_all_seven_cells():
    with pytest.raises(
        ValueError, match="cells .*'be1_male', .*'be3_female', 'others'"
    ):
        _report(_people().assign(weight_before=0.0))


@pytest.mark.parametrize("flag", [SEEKER, OTHER])
@pytest.mark.parametrize(
    "barred",
    [{"unemployment_pool_group": 4}, {"age": 17}, {"age": 65}, {"age": 70}],
)
def test_a_recipient_who_may_not_be_chosen_is_refused(flag, barred):
    person = _people(workers=100)
    one = _first(person, flag)
    for column, allowed in (("age", 18), ("age", 64), ("unemployment_pool_group", 1)):
        person.loc[one, column] = allowed
        _report(person)
    person.loc[one, list(barred)] = list(barred.values())
    with pytest.raises(ValueError, match="somebody who may not be chosen"):
        _report(person)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        *(
            (lambda p, c=column: p.drop(columns=c, inplace=True), f"no .*'{column}'")
            for column in report.COLUMNS
        ),
        (_set("weight_before", np.nan), "before calibration holds a value that isn't"),
        (_set("weight_after", np.inf), "after calibration holds a value that isn't"),
        (_set("weight_after", -1.0), "after calibration holds a negative value"),
        (_set(SEEKER, None), f"{SEEKER} must be true or false"),
        (_set(OTHER, 0.5), f"{OTHER} must be true or false"),
        (
            lambda p: p.__setitem__(FINAL, p[FINAL].astype(int)),
            f"{FINAL} must be true or false",
        ),
        (_set(FINAL, False), "true exactly when one of its two parts is"),
        (
            lambda p: p.drop(index=p.index[p["age"] < 18], inplace=True),
            "holds nobody under 18",
        ),
        (_set("person_id", 2), "holds somebody twice"),
        (_set("region_nuts1", "BE4"), "region_nuts1 holds unknown values"),
        (_set("labour_force_status", "asleep"), "labour_force_status holds unknown"),
        (_set("unemployment_pool_group", 0), "unemployment_pool_group holds unknown"),
        (
            lambda p: _set("weight_after", 1.0, p.index[p["age"] == 10][0])(p),
            "weights after differ inside a household",
        ),
    ],
)
def test_the_report_refuses(change, message):
    person = _people()
    _report(person)
    change(person)
    with pytest.raises(ValueError, match=message):
        _report(person)


# ---------------------------------------------------------------------------
# What is withheld
# ---------------------------------------------------------------------------


def _numbers(value, path=()):
    """Every number and text in the report, by its place."""
    if isinstance(value, dict):
        return {
            key: item
            for name, child in value.items()
            for key, item in _numbers(child, (*path, name)).items()
        }
    return {path: value}


#: Numbers that are no figure of the build.
FIXED = {"rate", "limit", "published", "heads_of_household", "cohabitants"}


def test_a_small_table_shows_verdicts_and_no_figure():
    person = _people(regions={"BE1": 2})
    shown, full = _report(person, internal=False), _report(person)
    assert shown["_notice"].startswith("Figures for 1 to 999 surveyed people are")
    assert full["_notice"] == "Internal: not for publication"
    for name, mark in full["marks"].items():
        assert shown["marks"][name]["passed"] is mark["passed"]
        assert shown["marks"][name].get("then") == mark.get("then")
    assert shown["marks"]["jobseekers_brussels"]["passed"] is False
    assert "withheld" not in json.dumps(full)
    for path, value in _numbers(shown).items():
        if isinstance(value, float | int) and not isinstance(value, bool):
            # A count of nobody may show, and so may what the build doesn't give.
            assert value == 0 or path[-1] in FIXED, (path, value)
    # The rate times a cell's people, and one person's weight, are figures too.
    cell = shown["marks"]["cell_be1_male"]
    assert {cell[name] for name in ("model", "published", "distance", "limit")} == {
        "withheld"
    }


@pytest.fixture(scope="module")
def large():
    """A table with 1,000 copies of each household or more."""
    return _people(copies=1_000, workers=2)


def _small(person, group, keep):
    """The table with only the first ``keep`` rows of a group's households."""
    homes = person.loc[group, "person_household_id"].unique()[keep:]
    return person[~person["person_household_id"].isin(homes)].reset_index(drop=True)


def test_a_large_table_shows_its_figures(large):
    shown, full = _report(large, internal=False), _report(large)
    hidden = {
        path
        for path, value in _numbers(shown).items()
        if value == "withheld" and path[-1] != "limit"
    }
    assert hidden == set()
    # Half of one person's weight is always withheld.
    limits = {path for path, value in _numbers(shown).items() if value == "withheld"}
    assert {path[1] for path in limits} == {n for n in MARKS if n.startswith("cell_")}
    assert shown["marks"]["under_25"] == full["marks"]["under_25"]


def test_figures_for_fewer_than_1000_surveyed_people_are_withheld(large):
    for keep, withheld in ((999, True), (1_000, False)):
        person = _small(large, large[OTHER], keep)
        found = _report(person, internal=False)
        row = found["without_a_mark"]["others_by_interview_status"]["disabled"]
        assert (row["people"] == "withheld") is withheld
        assert (found["cells"]["others"]["before"]["taken"] == "withheld") is withheld
        # Everybody paid less the jobseekers of the three regions gives them back.
        shown = [found["marks"][name]["model"] for name in MARKS[:4]]
        assert ("withheld" in shown) is withheld


def test_a_subtraction_cannot_give_a_withheld_figure_back(large):
    """Few young people in Brussels: the other two regions and the total would tell."""
    group = large[SEEKER] & (large["age"] < 25) & (large["region_nuts1"] == "BE1")
    person = _small(large, group, 500)
    found = _report(person, internal=False)
    young = [
        found["without_a_mark"]["under_25_by_region"][region]["people"]
        for region in RESIDENTS_REGIONS
    ]
    total = found["marks"]["under_25"]["model"]
    assert young[0] == "withheld"
    assert "withheld" in [*young[1:], total]
    # Few jobseekers with one status: the other statuses would tell.
    person = large.copy()
    person.loc[person.index[person[SEEKER]][:300], "labour_force_status"] = "employed"
    found = _report(person, internal=False)
    statuses = found["without_a_mark"]["jobseekers_by_interview_status"]
    assert statuses["employed"]["people"] == "withheld"
    regions = [found["marks"][name]["model"] for name in MARKS[:3]]
    assert "withheld" in [statuses["unemployed"]["people"], *regions]
    assert statuses["disabled"]["people"] == 0


def _few(person, regions, extra=lambda person: True):
    """The table with 400 homes of jobseekers left in each of these regions."""
    for region in regions:
        group = person[SEEKER] & (person["region_nuts1"] == region) & extra(person)
        person = _small(person, group, 400)
    return person


def test_two_small_groups_together_stay_hidden(large):
    """800 people in two groups: a total less the third group would give them."""
    codes = large.copy()
    first = codes.index[codes[SEEKER]]
    codes.loc[first, "unemployment_pool_group"] = 2
    codes.loc[first[:400], "unemployment_pool_group"] = 1
    codes.loc[first[400:800], "unemployment_pool_group"] = 3
    found = _report(codes, internal=False)
    by_code = found["without_a_mark"]["jobseekers_by_code"]
    assert found["marks"]["under_25"]["model"] != "withheld"
    assert [by_code[code]["people"] for code in "123"] == ["withheld"] * 3

    found = _report(_few(large, ["BE1", "BE2"]), internal=False)
    marks = found["marks"]
    assert marks["jobseekers_brussels"]["model"] == "withheld"
    assert marks["jobseekers_flanders"]["model"] == "withheld"
    assert marks["jobseekers_wallonia"]["model"] != "withheld"
    # Each of these gives all jobseekers, so Wallonia's would leave the 800.
    assert marks["under_25"]["model"] == marks["living_alone"]["model"] == "withheld"

    young = _few(large, ["BE1", "BE2"], lambda person: person["age"] < 25)
    found = _report(young, internal=False)
    by_region = found["without_a_mark"]["under_25_by_region"]
    assert found["marks"]["under_25"]["model"] != "withheld"
    assert {by_region[name]["people"] for name in RESIDENTS_REGIONS} == {"withheld"}


def test_two_answers_together_cannot_give_a_small_group(large):
    """Under 25, a jobseeker has code 1 or 3. So the share under 25 times all
    jobseekers, less code 3, would give the 60 who are young and have code 1."""
    person = large.copy()
    seekers = person.index[person[SEEKER]]
    ages = person.loc[seekers, "age"]
    # Many older people have code 1, so that code is no small group by itself.
    person.loc[seekers[ages == 30][:5_000], "unemployment_pool_group"] = 1
    person.loc[seekers[ages < 25][:60], "unemployment_pool_group"] = 1
    printed = _report(person, internal=False)
    regions = [printed["marks"][name]["model"] for name in MARKS[:3]]
    share = printed["marks"]["under_25"]["model"]
    code = printed["without_a_mark"]["jobseekers_by_code"]["3"]["people"]
    assert "withheld" in [*regions, share, code]


def test_the_command_writes_one_new_file(tmp_path, capsys):
    person = _people()
    path, out = tmp_path / "people.parquet", tmp_path / "report.json"
    person.to_parquet(path)
    report.main([str(path), "--out", str(out)])
    public = json.loads(out.read_text())
    assert public == json.loads(json.dumps(_report(person, internal=False)))
    for table in (public, public["marks"], public["marks"]["under_25"]):
        assert list(table) == sorted(table)
    with pytest.raises(SystemExit):
        report.main([str(path), "--out", str(out)])
    assert json.loads(out.read_text()) == public

    inside = tmp_path / "internal.json"
    report.main([str(path), "--out", str(inside), "--internal"])
    text = inside.read_text()
    assert text.startswith('{\n  "_notice": "Internal: not for publication"')
    assert "withheld" not in text
    assert json.loads(text) == json.loads(json.dumps(_report(person)))

    person.drop(columns="weight_after").to_parquet(path)
    with pytest.raises(ValueError, match="has no .'weight_after'"):
        report.main([str(path), "--out", str(tmp_path / "none.json")])
    assert not (tmp_path / "none.json").exists()
    capsys.readouterr()
    with pytest.raises(SystemExit):
        report.main(["--help"])
    help_text = capsys.readouterr().out
    assert "isn't an output of the graph" in help_text
    assert "people on be.family_benefits" in help_text
