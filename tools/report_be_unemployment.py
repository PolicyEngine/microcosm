#!/usr/bin/env python3
"""Put Belgium's unemployment step beside the published figures.

``unemployment_report`` takes the people of a finished build and returns one dictionary:
the marks, which were fixed before any build, and the counts behind them. It fits
nothing and changes no figure. ``main`` reads the file named on its command line and
writes one JSON file. It finds no build by itself.

Figures for fewer than ``SMALLEST_GROUP`` surveyed people are withheld, unless
``--internal`` asks for everything. Every verdict is worked out on the full figures.

The draw aims at ONEM's counts, so hitting them says nothing about the rule. The tests
are age, living alone and the regions, all after calibration.

A build may also say who is self-employed as main work. The caller gives that state,
``who``, ``income`` or ``off``, and the table is checked against it. With ``who`` nobody with that
flag may be paid, and the report adds the supply of all seven draws, a check of the
pool, one more figure by age and the blind test of the rule, ``V_women``. Every mark
says whether it is an aim, a test or a check. A public report then holds verdicts only.
An internal one gives at most the gap of the blind test. Its parts are in no file.
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

from tools.build_be_transport_graph import (
    BARRED_FROM_POOL,
    GROSS_INCOME,
    IN_POOL,
    JOB_FLAG,
    JOBSEEKER_FLAG,
    MAIN_WORK_FLAG,
    NET_CONTRIBUTION,
    NET_INCOME,
    OTHER_FLAG,
    RECEIVES_PENSION,
    REGIONS,
    SELF_INCOME,
    SELF_OFF,
    SELF_WHO,
    SIDE_WORK_FLAG,
    UNEMPLOYMENT_AGES,
    UNEMPLOYMENT_FLAG,
    UNEMPLOYMENT_POOL,
)
from tools.generate_be_target_references import SEXES
from tools.report_be_jobs import (
    AIM,
    CHECK,
    INTERNAL_NOTICE,
    NOT_MEASURED,
    SMALLEST_GROUP,
    TEST,
    WITHHELD,
    WITHHELD_NOTICE,
    _with_small,
    _withhold,
)
from tools.report_be_work_income import (
    EACH,
    VERDICTS_NOTICE,
    one_per_person,
    public_copy,
    self_employment_step,
    surveyed_people,
    within,
)

#: The first key in the sorted file.
NOTICE = "_notice"
ANNUAL_REPORT = "ONEM, annual report 2025, average payments a month"
OVERVIEW = "ONEM, Aperçu statistique 2025, average payments a month"
_STATUS = "onem_rva.unemployment_region_status.cy2025."
_AGE = "onem_rva.unemployment_region_age_duration.cy2025.under_25."
_OLD = "onem_rva.unemployment_age_50_plus.cy2025.jobseeker.country"
_HOME = "onem_rva.unemployment_region_household.cy2025.BE"
_SEX = "onem_rva.unemployment_sex_household.cy2025."
_PARTS = "onem_rva.unemployment.cy2025.complete_unemployment.parts.country"
_STATBEL = "statbel.population_structure.cy2025.people.by_nuts1_age_sex"
RESIDENTS = "Statbel, residents on 1 January 2025"
#: Every published figure: the value, its source and Chronicle's record set.
PUBLISHED = {
    "everybody_paid": (
        326_794,
        ANNUAL_REPORT,
        "onem_rva.unemployment.cy2025.complete_unemployment.country",
    ),
    "not_registered": (7_248, ANNUAL_REPORT, _PARTS),
    "exemptions": (31_469, ANNUAL_REPORT, _PARTS),
    "jobseekers": (
        288_077.25,
        f"{OVERVIEW}, the sum of its six statuses",
        "onem_rva.unemployment_status.cy2025.jobseeker.country",
    ),
    "jobseekers_brussels": (61_303.00, OVERVIEW, f"{_STATUS}brussels"),
    "jobseekers_flanders": (105_917.33, OVERVIEW, f"{_STATUS}flanders"),
    "jobseekers_wallonia_excl_dg": (
        119_536.08,
        OVERVIEW,
        f"{_STATUS}wallonia_excl_dg",
    ),
    "jobseekers_german_speaking_community": (
        1_320.83,
        OVERVIEW,
        f"{_STATUS}german_speaking_community",
    ),
    "sex_table_male": (151_597.83, OVERVIEW, f"{_SEX}male.country"),
    "sex_table_female": (111_595.67, OVERVIEW, f"{_SEX}female.country"),
    "sex_table_all": (
        263_193.50,
        f"{OVERVIEW}. The model applies the national shares of women and men to all "
        "regional payments to registered jobseekers. ONEM's table by sex covers only "
        "work-based admissions (91.4% of those payments). It excludes admissions "
        "after studies and appears to omit most cases with a company supplement.",
        f"{_SEX}all.country",
    ),
    "under_25": (21_304.33, OVERVIEW, f"{_AGE}BE"),
    "under_25_brussels": (2_156.42, OVERVIEW, f"{_AGE}brussels"),
    "under_25_flanders": (7_519.67, OVERVIEW, f"{_AGE}flanders"),
    "under_25_wallonia_excl_dg": (11_539.25, OVERVIEW, f"{_AGE}wallonia_excl_dg"),
    "under_25_german_speaking_community": (
        89.00,
        OVERVIEW,
        f"{_AGE}german_speaking_community",
    ),
    "50_and_over": (93_545.83, OVERVIEW, _OLD),
    "60_and_over": (35_731.08, OVERVIEW, _OLD),
    "heads_of_household": (73_719.58, OVERVIEW, _HOME),
    "living_alone": (81_312.00, OVERVIEW, _HOME),
    "cohabitants": (133_037.33, OVERVIEW, _HOME),
    "residents_be1_male": (409_193, RESIDENTS, _STATBEL),
    "residents_be1_female": (412_811, RESIDENTS, _STATBEL),
    "residents_be2_male": (2_042_553, RESIDENTS, _STATBEL),
    "residents_be2_female": (2_014_794, RESIDENTS, _STATBEL),
    "residents_be3_male": (1_111_407, RESIDENTS, _STATBEL),
    "residents_be3_female": (1_108_708, RESIDENTS, _STATBEL),
}
WALLONIA = ("wallonia_excl_dg", "german_speaking_community")
#: Each region of the model, its name, and the ONEM areas that make it up.
REGION_AREAS = {
    "BE1": ("Brussels", ("brussels",)),
    "BE2": ("Flanders", ("flanders",)),
    "BE3": ("Wallonia, German-speaking Community included", WALLONIA),
}
STOP = "Stop: a code fault."
FIT_REGIONS = "The next run also fits the regions. The rule stays."
FAULTY_FIT = "A fault in the fit."
RULE_FAILED = (
    "The rule failed this test. The flag serves calibration only, and a change to the "
    "rule must name a new test, because this one is used up."
)
NO_EVIDENCE = "The draw aims at this count, so a pass is no evidence for the rule."
#: The interview statuses, in words. The first three are the known weakness.
STATUSES = {
    "disabled": "disabled at the interview, a known weakness of the rule",
    "other_inactive": "not working and not looking at the interview, for another "
    "reason than retirement or disability: a known weakness of the rule",
    "employed": "employed at the interview, a known weakness of the rule",
    "unemployed": "unemployed at the interview",
    "retired": "retired at the interview",
    "not_classified": "without a known status at the interview",
}
CODES = {
    1: "worked and looked for work in the year",
    2: "no work, 25 or over",
    3: "no work, under 25, unemployed at the interview",
}
COLUMNS = (
    "person_id",
    "person_household_id",
    "age",
    "sex",
    "region_nuts1",
    "community_code",
    "labour_force_status",
    "weeks_looking_for_work",
    "usual_weekly_hours",
    "enrolled_full_time",
    JOB_FLAG,
    UNEMPLOYMENT_POOL,
    JOBSEEKER_FLAG,
    OTHER_FLAG,
    UNEMPLOYMENT_FLAG,
)
#: The jobs step's two flags. The report says "not measured" without them.
PROFIT_FLAGS = ("has_us_nonfarm_profit", "has_us_farm_profit")

#: What the person table must also hold while the build says who is self-employed.
WHO_COLUMNS = (MAIN_WORK_FLAG, "take_up_seed", "source_household_id")
#: And what it must hold too while the build maps what they earn.
INCOME_STATE_COLUMNS = (SIDE_WORK_FLAG, NET_INCOME, NET_CONTRIBUTION, GROSS_INCOME)
SHORT = (
    "Stop: too few people may be chosen here. Don't lower a rate and don't try other "
    "random numbers."
)
AGE_GAP = "under_25_wallonia_less_brussels"
CASE_V_MARKS = ("under_25", "60_and_over", "50_and_over", "living_alone", AGE_GAP)
CASE_V = (
    "An earlier test build missed the test of jobseekers living alone. That stays in "
    "force (case V): the flag serves calibration only, and there is no breakdown of "
    "recipients."
)
KNOWN_MISS = (
    "A known miss, not a blind test: an earlier test build's report already held the "
    "model's counts. A miss is expected and is no news."
)
#: The blind test of the rule, fixed before anybody saw the model's figure. A reserve
#: test shares its younger women. So nothing here may give away how many of either age
#: group live alone, and nobody works the reserve out before this one is used up.
BLIND_MARK = "V_women"
BLIND_TEST = (
    f"{BLIND_MARK} is the blind test of the unemployment rule. Its first reading, on "
    "the build's own draws, decides. No later reading turns a miss into a pass."
)
BLIND_SOURCE = (
    "ONEM, Statistiques interactives, Chômeurs complets indemnisés demandeurs "
    "d'emploi, 2025, average of twelve months, by age, sex and household type, read on "
    "26 December 2026: https://interactivestats.services.rvaonem.fgov.be/"
    "interactivestats/population/completeUnemploymentJobSeeker.jsf"
)
#: Women among jobseekers on full benefit: the youngest and the oldest age, how many
#: live alone and how many there are, as ONEM prints them. The older group comes first.
BLIND_COUNTS = {
    "women_50_and_over": ((50, 64), 11_694, 38_039),
    "women_25_to_49": ((25, 49), 13_852, 75_995),
}
BLIND_MISS = (
    "The rule failed its blind test, with the consequence of case V: the flag serves "
    "calibration only, and there is no breakdown of recipients."
)
BLIND_NOTE = (
    "A pass lifts nothing that another mark forbids. The gap is withheld if either age "
    f"group has fewer than {SMALLEST_GROUP:,} different surveyed people. A public "
    "report never holds it, and no report gives its parts."
)
#: The kind of each mark in that state. A cell's mark is an aim, and its supply a check.
KINDS = {
    **dict.fromkeys(
        (
            *(f"jobseekers_{name}" for name in ("brussels", "flanders", "wallonia")),
            "everybody_paid",
        ),
        AIM,
    ),
    **dict.fromkeys((*CASE_V_MARKS, BLIND_MARK), TEST),
    AGE_GAP: CHECK,
    **dict.fromkeys(
        (
            "two_flags",
            "job_and_flag",
            "pension_and_flag",
            "job_and_main_work",
            "main_work_and_flag",
            "pool_as_declared",
        ),
        CHECK,
    ),
}
_MARK = (
    *("label", "kind", "unit", "passed", "then", "note", "known"),
    *("published_is", "limit_is"),
)
_SOURCE = {EACH: dict.fromkeys(("figure", "source", "record_set"))}
_CELL_MARK = {**dict.fromkeys(_MARK), "source": _SOURCE}
#: All that a public report holds in that state. In the marks on the seven cells, the
#: number wanted and the limit come from the model's people.
WHO_PUBLIC = {
    **dict.fromkeys((NOTICE, "state", "case_v", "blind_test")),
    "marks": {
        EACH: {**_CELL_MARK, "published": None, "limit": None},
        **{
            f"cell_{name}": _CELL_MARK
            for name in (
                *(f"{region.lower()}_{sex}" for region in REGIONS for sex in SEXES),
                "others",
            )
        },
    },
}


def _published(*names):
    """The sum of some published figures."""
    return math.fsum(PUBLISHED[name][0] for name in names)


def _source(*names):
    return [
        {"figure": name, "source": source, "record_set": record_set}
        for name in names
        for _, source, record_set in [PUBLISHED[name]]
    ]


def cell_rates():
    """The seven rates and the names of the figures behind each, from what is published.

    They don't come from the build, so a fault in its rows shows.
    """
    rates = {}
    for region, (_, areas) in REGION_AREAS.items():
        for sex in SEXES:
            above = [f"jobseekers_{area}" for area in areas]
            split = [f"sex_table_{sex}", "sex_table_all"]
            below = f"residents_{region.lower()}_{sex}"
            share = _published(split[0]) / _published(split[1])
            rate = _published(*above) * share / _published(below)
            rates[f"{region.lower()}_{sex}"] = rate, [*above, *split, below]
    others = ["not_registered", "exemptions"]
    residents = [name for name in PUBLISHED if name.startswith("residents_")]
    rates["others"] = (
        _published(*others) / _published(*residents),
        [*others, *residents],
    )
    return rates


def _flag(person, name):
    column = person[name]
    if not pd.api.types.is_bool_dtype(column.dtype) or column.isna().any():
        raise ValueError(f"{name} must be true or false for everybody.")
    return column.to_numpy(dtype=bool)


def _known(person, name, values):
    if wrong := sorted(set(person[name].astype(object)) - set(values), key=str):
        raise ValueError(f"{name} holds unknown values: {wrong[:3]}.")


def _check(person, weights):
    """Refuse a table that isn't the whole, finished population."""
    if missing := [name for name in COLUMNS if name not in person]:
        raise ValueError(f"The person table has no {missing}.")
    if not person["person_id"].is_unique:
        raise ValueError("The person table holds somebody twice.")
    _known(person, "region_nuts1", REGIONS)
    _known(person, "sex", SEXES)
    _known(person, "labour_force_status", STATUSES)
    _known(person, UNEMPLOYMENT_POOL, (*IN_POOL, BARRED_FROM_POOL))
    if not (one_per_person("age", person["age"], len(person)) < 18).any():
        raise ValueError(
            "The person table holds nobody under 18. It must hold everybody, or "
            "families would look like people living alone."
        )
    homes = person["person_household_id"].to_numpy()
    for name, values in weights.items():
        if (pd.Series(values).groupby(homes).nunique() > 1).any():
            raise ValueError(f"The weights {name} differ inside a household.")


class _Figures:
    """The report's figures, each with the people behind it.

    ``_withhold`` takes them in this order, so the most useful come first. With ``who``
    nothing is listed: a public report then holds no figure, and among the groups are
    those of the blind tests.
    """

    def __init__(self, who):
        self.listed, self.who = [], who

    def add(self, measure, holder, keys, groups):
        if not self.who:
            self.listed.append((measure, holder, keys, groups))

    def parts(self, measure, groups):
        """Groups that a subtraction could give, though no figure shows them."""
        self.add(measure, None, (), _with_small(groups))


def _mark(label, model, published, limit, unit, then, source, distance=None, **more):
    """One mark. A value on its limit passes."""
    if model is None:
        model, passed = NOT_MEASURED, None
        distance = None
    else:
        distance = abs(model - published) if distance is None else distance
        passed = within(distance, limit)
    return {
        "label": label,
        "model": model,
        "published": published,
        "distance": distance,
        "limit": limit,
        "unit": unit,
        "passed": passed,
        "source": source,
        **more,
        **({"then": then} if passed is False else {}),
    }


def _percent_mark(label, model, names, limit, then, **more):
    """A count beside a published one. The limit is a percentage of the latter."""
    published = _published(*names)
    return _mark(
        label,
        model,
        published,
        limit,
        "people, with the distance and the limit in percent",
        then,
        _source(*names),
        distance=100 * abs(model - published) / published,
        **more,
    )


def _share(counted, among, weights):
    """The weighted percentage of ``among`` who are ``counted``. None if nobody is."""
    whole = weights[among].sum()
    return float(100 * weights[among & counted].sum() / whole) if whole else None


def _split(counted, among):
    return [among & counted, among & ~counted]


def _seven_cells(person, seeker, other, pool):
    """Each cell: who is in it, who may be chosen and who was."""
    age, (first, last) = person["age"].to_numpy(), UNEMPLOYMENT_AGES
    grown = (age >= first) & (age <= last)
    cells = {}
    for region in REGIONS:
        for sex in SEXES:
            place = (person["region_nuts1"] == region) & (person["sex"] == sex)
            members = grown & place.to_numpy(dtype=bool)
            name = f"{region.lower()}_{sex}"
            cells[name] = members, members & pool, members & seeker
    # The second draw takes from those whom the first one left.
    cells["others"] = grown, grown & pool & ~seeker, grown & other
    return cells


def _check_cells(cells, pool, final, before):
    """Refuse an empty cell, and a recipient whom the step can't have chosen."""
    if empty := [name for name, (held, *_) in cells.items() if not before[held].any()]:
        raise ValueError(f"Nobody has a weight before calibration in cells {empty}.")
    grown, *_ = cells["others"]
    if (final & ~(grown & pool)).any():
        first, last = UNEMPLOYMENT_AGES
        raise ValueError(
            f"{UNEMPLOYMENT_FLAG} is true for somebody who may not be chosen, with "
            f"{UNEMPLOYMENT_POOL} {BARRED_FROM_POOL} or an age outside {first} to "
            f"{last}."
        )


def _cell_marks(cells, before, figures):
    marks = {}
    for name, (rate, names) in cell_rates().items():
        members, _, taken = cells[name]
        mark = marks[f"cell_{name}"] = _mark(
            f"The number taken in the cell {name}, before calibration",
            float(before[taken].sum()),
            float(rate * before[members].sum()),
            float(before[members].max() / 2),
            "people",
            STOP,
            _source(*names),
            published_is="The rate from published figures times the model's people of "
            "18 to 64 in the cell",
            limit_is="Half of the heaviest person's weight in the cell",
        )
        one = np.zeros(len(members), dtype=bool)
        one[np.where(members, before, -1).argmax()] = True
        figures.add("before", mark, ("published",), [members])
        figures.add("before", mark, ("model", "distance"), [taken, members])
        figures.add("before", mark, ("limit",), [one])
    return marks


def _supply_marks(cells, before):
    """Whether each of the seven draws had enough people, and the scarcest one.

    The seventh takes from those whom the first six left.
    """
    marks, ratios = {}, {}
    for name, (rate, names) in cell_rates().items():
        members, free, _ = cells[name]
        ratios[name] = float(before[free].sum() / (rate * before[members].sum()))
        marks[f"supply_{name}"] = _mark(
            f"The people who may be chosen in the cell {name}, over the number wanted, "
            "before calibration",
            ratios[name],
            1,
            0,
            "a ratio, which must be 1 or more",
            SHORT,
            _source(*names),
            distance=0.0 if within(1, ratios[name]) else 1 - ratios[name],
        )
    scarcest = min(ratios, key=ratios.get)
    return marks, {
        "label": "The least supply over demand of all seven draws, before calibration",
        "cell": scarcest,
        "ratio": ratios[scarcest],
    }


def _declared_pool(person):
    """Each person's group in the pool, worked out again from their answers."""
    age, status = person["age"].to_numpy(), person["labour_force_status"].to_numpy()
    hours = person["usual_weekly_hours"].to_numpy(dtype=float)
    weeks = person["weeks_looking_for_work"].to_numpy(dtype=float)
    first, last = UNEMPLOYMENT_AGES
    barred = (age < first) | (age > last)
    for name in ("enrolled_full_time", JOB_FLAG, MAIN_WORK_FLAG, RECEIVES_PENSION):
        if name in person:
            barred |= _flag(person, name)
    idle = hours == 0
    return np.select(
        [
            barred,
            (hours > 0) & (weeks > 0),
            idle & (age >= 25) & (status != "retired"),
            idle & (age < 25) & (status == "unemployed"),
        ],
        [BARRED_FROM_POOL, *IN_POOL],
        BARRED_FROM_POOL,
    )


def _main_work_marks(person, any_flag):
    """Nobody mainly works for themselves and has a job or a payment."""
    main, marks = _flag(person, MAIN_WORK_FLAG), {}
    for name, (label, group) in {
        "main_work_and_flag": (
            "Self-employment as main work and a flag",
            main & any_flag,
        ),
        "job_and_main_work": (
            "A Belgian job and self-employment as main work",
            main & _flag(person, JOB_FLAG),
        ),
        "pool_as_declared": (
            "People whose group in the pool isn't the one that their answers give",
            person[UNEMPLOYMENT_POOL].to_numpy() != _declared_pool(person),
        ),
    }.items():
        marks[name] = _mark(label, int(group.sum()), 0, 0, "surveyed people", STOP, [])
    return marks


def _age_gap(person, seeker, after):
    """The share under 25 among jobseekers of Wallonia, less that of Brussels.

    Wallonia includes the German-speaking Community. The draw reads neither count of
    people under 25. The limit is half the published gap, so a flat gap misses.
    """
    young, region = person["age"].to_numpy() < 25, person["region_nuts1"].to_numpy()
    shares, published, names = [], [], []
    for code in ("BE3", "BE1"):
        here = seeker & (region == code)
        _, areas = REGION_AREAS[code]
        above, below = (
            [f"{kind}_{area}" for area in areas] for kind in ("under_25", "jobseekers")
        )
        shares.append(_share(young, here, after))
        published.append(100 * _published(*above) / _published(*below))
        names += [*above, *below]
    gap = published[0] - published[1]
    mark = _mark(
        "Jobseekers under 25: the share in Wallonia, German-speaking Community "
        "included, less the share in Brussels, after calibration",
        None if None in shares else shares[0] - shares[1],
        gap,
        gap / 2,
        "points of percent of jobseekers",
        "Calibration only, as before. This was expected.",
        _source(*names),
        known=KNOWN_MISS,
    )
    return {AGE_GAP: mark}


def _blind_test(person, seeker, alone, after):
    """Women who live alone: their share at 50 and over, less their share at 25 to 49.

    Only the verdict and the gap leave this function. The two shares and the people
    behind them go into no list, figure, message or file. The gap stays here too if
    either age group is small, whatever the kind of report.
    The limit is half the published gap, so a flat gap misses.
    """
    women = seeker & (person["sex"] == "female").to_numpy(dtype=bool)
    age, shares, groups, published = person["age"].to_numpy(), [], [], []
    for (first, last), single, everybody in BLIND_COUNTS.values():
        group = women & (age >= first) & (age <= last)
        groups.append(group)
        shares.append(_share(alone, group, after))
        published.append(100 * single / everybody)
    gap = published[0] - published[1]
    mark = _mark(
        "Women among jobseekers: the share living alone at 50 and over, less the share "
        "at 25 to 49, after calibration",
        None if None in shares else shares[0] - shares[1],
        gap,
        gap / 2,
        "points of percent of women among jobseekers",
        BLIND_MISS,
        [{"figure": name, "source": BLIND_SOURCE} for name in BLIND_COUNTS],
        note=BLIND_NOTE,
    )
    surveyed = surveyed_people(person)
    few = any(len(np.unique(surveyed[group])) < SMALLEST_GROUP for group in groups)
    if few and mark["passed"] is not None:
        mark |= {"model": WITHHELD, "distance": WITHHELD}
    return {BLIND_MARK: mark}


def _fault_marks(person, seeker, other, final, figures):
    """People who break Belgium's rules. These count rows, so no weight hides one."""
    any_flag = seeker | other | final
    pairs = {
        "two_flags": ("Both benefits' flags", seeker & other),
        "job_and_flag": (
            "A Belgian job and a flag",
            _flag(person, JOB_FLAG) & any_flag,
        ),
        "pension_and_flag": ("A Belgian legal pension and a flag", None),
    }
    if RECEIVES_PENSION in person:
        label, _ = pairs["pension_and_flag"]
        pairs["pension_and_flag"] = label, _flag(person, RECEIVES_PENSION) & any_flag
    marks = {}
    for name, (label, group) in pairs.items():
        model = None if group is None else int(group.sum())
        mark = marks[name] = _mark(label, model, 0, 0, "surveyed people", STOP, [])
        if group is not None:
            figures.add("rows", mark, ("model", "distance"), [group])
    return marks


def _tests(person, seeker, final, alone, after, figures):
    """The marks after calibration. All but one count registered jobseekers."""
    age, region = person["age"].to_numpy(), person["region_nuts1"].to_numpy()
    marks = {}
    for code, (place, areas) in REGION_AREAS.items():
        group = seeker & (region == code)
        name = f"jobseekers_{place.partition(',')[0].lower()}"
        marks[name] = _percent_mark(
            f"Jobseekers in {place}, after calibration",
            float(after[group].sum()),
            [f"jobseekers_{area}" for area in areas],
            5,
            FIT_REGIONS,
        )
        figures.add("after", marks[name], ("model", "distance"), [group])
    marks["everybody_paid"] = _percent_mark(
        "Everybody paid, after calibration",
        float(after[final].sum()),
        ["everybody_paid"],
        5,
        FAULTY_FIT,
        note=NO_EVIDENCE,
    )
    figures.add("after", marks["everybody_paid"], ("model", "distance"), [final])
    for name, label, counted, whole, limit in (
        ("under_25", "Jobseekers under 25", age < 25, ["jobseekers"], 2.5),
        ("60_and_over", "Jobseekers of 60 and over", age >= 60, ["jobseekers"], 2.5),
        ("50_and_over", "Jobseekers of 50 and over", age >= 50, ["jobseekers"], 5),
        (
            "living_alone",
            "Jobseekers living alone",
            alone,
            ["heads_of_household", "living_alone", "cohabitants"],
            5,
        ),
    ):
        marks[name] = _mark(
            f"{label}, after calibration",
            _share(counted, seeker, after),
            100 * _published(name) / _published(*whole),
            limit,
            "percent of jobseekers, with the distance and the limit in points",
            RULE_FAILED,
            _source(name, *(item for item in whole if item != name)),
        )
        figures.add(
            "after", marks[name], ("model", "distance"), _split(counted, seeker)
        )
    marks["living_alone"]["note"] = (
        "Alone means the only person in the model's household. ONEM's type is a legal "
        "status, so the match is loose."
    )
    return marks


def _cell_table(cells, weights, figures):
    """People, rate, number wanted and taken, and the pool, at both weights."""
    table = {}
    for name, (rate, _) in cell_rates().items():
        members, pool, taken = cells[name]
        table[name] = {"rate": rate}
        for when, values in weights.items():
            people, held, got = (
                float(values[group].sum()) for group in (members, pool, taken)
            )
            row = table[name][when] = {
                "people": people,
                "wanted": rate * people,
                "taken": got,
                "in_pool": held,
                "taken_over_pool": got / held if held else None,
            }
            figures.add(when, row, ("people", "wanted"), [members])
            figures.add(when, row, ("taken",), [taken])
            figures.add(when, row, ("in_pool",), [pool])
            figures.add(when, row, ("taken_over_pool",), _split(taken, pool))
            figures.parts(when, [taken & pool, pool & ~taken, members & ~pool])
            figures.parts(when, [taken, members & ~taken])
    return table


def _printed(person, seeker, other, final, alone, weights, figures):
    """What the report prints without a mark. After calibration, unless it says not."""
    after = weights["after"]
    age, sex, region, status, code = (
        person[name].to_numpy()
        for name in (
            "age",
            "sex",
            "region_nuts1",
            "labour_force_status",
            UNEMPLOYMENT_POOL,
        )
    )
    weeks = one_per_person(
        "weeks_looking_for_work", person["weeks_looking_for_work"], len(person)
    )
    hours = one_per_person(
        "usual_weekly_hours", person["usual_weekly_hours"], len(person)
    )

    def count(group, label, *names, when="after", **more):
        values = weights[when]
        row = {"label": label, "people": float(values[group].sum()), **more}
        if names:
            row |= {"published": _published(*names), "source": _source(*names)}
        figures.add(when, row, ("people",), [group])
        return row

    def share(counted, among, label, **more):
        row = {"label": label, "percent": _share(counted, among, after), **more}
        figures.add("after", row, ("percent",), _split(counted, among))
        return row

    ages = [(0, 25), (25, 50), (50, 60), (60, 200)]
    german = (person["community_code"] == "german").to_numpy(dtype=bool)
    everybody = np.ones(len(person), dtype=bool)
    # Every answer that a figure below or a mark splits people by.
    answers = [
        [code == number for number in CODES],
        [status == name for name in STATUSES],
        [region == name for name in REGIONS],
        [sex == name for name in SEXES],
        [(age >= first) & (age < last) for first, last in ages],
        _split(alone, everybody),
        _split(weeks < 13, everybody),
        _split(hours > 0, everybody),
        _split(german, everybody),
    ]
    profit = None
    if all(name in person for name in PROFIT_FLAGS):
        nonfarm, farm = (_flag(person, name) for name in PROFIT_FLAGS)
        profit = nonfarm | farm
        answers.append(_split(profit, everybody))
    for answer in answers:
        for group in (seeker, other):
            figures.parts("after", [group & part for part in answer])

    printed = {
        "everybody_paid_before_calibration": count(
            final,
            "Everybody paid, before calibration",
            "everybody_paid",
            when="before",
            note="They needn't match: the rates meet the model's own population.",
        )
    }
    for kind, group in (("jobseekers", seeker), ("others", other)):
        printed[f"{kind}_by_code"] = {
            str(number): count(group & (code == number), words)
            for number, words in CODES.items()
        }
        printed[f"{kind}_by_interview_status"] = {
            name: count(group & (status == name), words)
            for name, words in STATUSES.items()
        }
        figures.parts("before", [group & (region == name) for name in REGIONS])
        figures.parts("before", [group & (sex == name) for name in SEXES])
        # Two answers can decide a third: under 25, a jobseeker has code 1 or 3. So a
        # subtraction can give a group that two answers make together. List them all.
        for one, two in combinations(answers, 2):
            figures.parts(
                "after", [group & first & second for first, second in product(one, two)]
            )
    looked = seeker & (code == 1)
    printed["looked_for_fewer_than_13_weeks"] = count(
        looked & (weeks < 13),
        "Jobseekers who worked and looked for work, with fewer than 13 weeks looking",
    )
    figures.parts("after", _split(weeks < 13, looked))
    # ONEM's share who are unemployed for less than a year would stand beside this one.
    # Nobody has checked that figure at its source, so it isn't here.
    printed["worked_part_of_the_year"] = share(
        hours > 0, seeker, "Jobseekers who worked part of the year, in percent"
    )
    types = ("heads_of_household", "living_alone", "cohabitants")
    printed["in_households_of_two_or_more"] = share(
        ~alone,
        seeker,
        "Jobseekers in households of two or more, in percent",
        published={
            name: 100 * _published(name) / _published(*types)
            for name in ("heads_of_household", "cohabitants")
        },
        source=_source(*types),
        note="ONEM's two types depend on a relative's income, so the model can't tell "
        "them apart.",
    )
    printed["living_alone_by_sex"] = {
        name: share(
            alone, seeker & (sex == name), f"Living alone, in percent of {name}"
        )
        for name in SEXES
    }
    young = {}
    for name, (place, areas) in REGION_AREAS.items():
        here = seeker & (region == name)
        young[name] = count(
            here & (age < 25),
            f"Jobseekers under 25 in {place}",
            *(f"under_25_{area}" for area in areas),
        )
        figures.parts("after", _split(age < 25, here))
    figures.parts("after", [seeker & (age < 25) & (region == r) for r in REGIONS])
    printed["under_25_by_region"] = young
    printed["german_speaking_community"] = count(
        seeker & german,
        "Jobseekers in the German-speaking Community",
        "jobseekers_german_speaking_community",
        note="Expect too many: the Walloon rate is applied there.",
    )
    figures.parts("after", _split(german, seeker & (region == "BE3")))
    label = "Recipients with US self-employment profit"
    if profit is not None:
        printed["with_us_self_employment_profit"] = count(final & profit, label)
        figures.parts("after", _split(profit, final))
    else:
        printed["with_us_self_employment_profit"] = {
            "label": label,
            "people": NOT_MEASURED,
        }
    return printed


def unemployment_report(person, before, after, *, state, internal=False):
    """One dictionary: marks, counts and labels. Writes nothing.

    ``person`` holds everybody in the finished build. ``before`` and ``after`` are each
    person's household weight before and after calibration, in the table's order.
    Figures for small groups are withheld, unless the report is ``internal``.
    ``state`` says whether the build says who is self-employed: ``who``, ``income`` or ``off``. With
    ``who`` the table also holds ``WHO_COLUMNS``, and the report holds no figure from
    the model, unless it is ``internal``.
    """
    count = len(person)
    who = self_employment_step(person, state, WHO_COLUMNS)
    weights = {
        "before": one_per_person("The weights before calibration", before, count),
        "after": one_per_person("The weights after calibration", after, count),
    }
    _check(person, weights)
    seeker, other, final = (
        _flag(person, name) for name in (JOBSEEKER_FLAG, OTHER_FLAG, UNEMPLOYMENT_FLAG)
    )
    if (final != (seeker | other)).any():
        raise ValueError(
            f"{UNEMPLOYMENT_FLAG} must be true exactly when one of its two parts is."
        )
    if who and (final & _flag(person, MAIN_WORK_FLAG)).any():
        raise ValueError(
            "Somebody whose main work is self-employment is paid unemployment benefit. "
            "Stop: a fault in the code."
        )
    _flag(person, "enrolled_full_time")
    homes = person["person_household_id"]
    alone = (homes.map(homes.value_counts()) == 1).to_numpy(dtype=bool)
    pool = person[UNEMPLOYMENT_POOL].isin(IN_POOL).to_numpy(dtype=bool)
    cells = _seven_cells(person, seeker, other, pool)
    _check_cells(cells, pool, final, weights["before"])
    figures = _Figures(who)
    marks = _tests(person, seeker, final, alone, weights["after"], figures)
    if who:
        marks |= _age_gap(person, seeker, weights["after"])
        marks |= _blind_test(person, seeker, alone, weights["after"])
    marks |= _fault_marks(person, seeker, other, final, figures)
    more = {}
    if who:
        marks |= _main_work_marks(person, final)
        supply, least = _supply_marks(cells, weights["before"])
        marks |= supply
        more = {
            "state": state,
            "least_supply_over_demand": least,
            "case_v": CASE_V,
            "blind_test": BLIND_TEST,
        }
    marks |= _cell_marks(cells, weights["before"], figures)
    if who:
        for name, mark in marks.items():
            cell = AIM if name.startswith("cell_") else CHECK
            mark["kind"] = KINDS.get(name, cell)
    report = {
        NOTICE: INTERNAL_NOTICE
        if internal
        else f"{VERDICTS_NOTICE} A mark that nobody could measure has passed: null."
        if who
        else WITHHELD_NOTICE,
        **more,
        "marks": marks,
        "cells": _cell_table(cells, weights, figures),
        "without_a_mark": _printed(
            person, seeker, other, final, alone, weights, figures
        ),
    }
    if who and (not internal or state == SELF_INCOME):
        return public_copy(report, WHO_PUBLIC)
    if not internal:
        _withhold(figures.listed, count)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="PEOPLE.parquet isn't an output of the graph. Whoever runs a build "
        "writes it\nfrom the people on be.family_benefits, everybody included. Its "
        "columns are\n"
        + "\n".join(f"  {name}" for name in (*COLUMNS, "weight_before", "weight_after"))
        + "\nThe last two are each person's household weight before and after "
        "be.calibrate.\nAdd receives_legal_pension when the pension step is on, or its "
        "mark isn't measured.\nAdd the jobs step's "
        + " and ".join(PROFIT_FLAGS)
        + ".\nIf the build says who is self-employed, add\n"
        + "\n".join(f"  {name}" for name in WHO_COLUMNS)
        + "\nIf it also maps their incomes, add\n"
        + "\n".join(f"  {name}" for name in INCOME_STATE_COLUMNS),
    )
    parser.add_argument("people", type=Path, help="PEOPLE.parquet, described below")
    parser.add_argument("--out", type=Path, required=True, help="JSON: a new file")
    parser.add_argument(
        "--state",
        choices=(SELF_OFF, SELF_WHO, SELF_INCOME),
        required=True,
        help="The self-employment state of the build. The table is checked against it",
    )
    parser.add_argument(
        "--internal",
        action="store_true",
        help=f"Write every figure, also those for fewer than {SMALLEST_GROUP} surveyed "
        f"people, except the parts of the blind test {BLIND_MARK} and its gap for a "
        "small group. The file then isn't for publication",
    )
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"{args.out} exists already.")
    person = pd.read_parquet(args.people)
    if missing := {"weight_before", "weight_after"} - set(person):
        raise ValueError(f"The person table has no {sorted(missing)}.")
    report = unemployment_report(
        person,
        person["weight_before"],
        person["weight_after"],
        state=args.state,
        internal=args.internal,
    )
    text = json.dumps(
        report, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False
    )
    # Mode "x" also refuses a file that appeared since the first check.
    with args.out.open("x") as out:
        out.write(text + "\n")


if __name__ == "__main__":
    main()
