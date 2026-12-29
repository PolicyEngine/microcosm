#!/usr/bin/env python3
"""Put Belgium's job step beside the published figures.

``jobs_report`` takes finished tables and returns one dictionary: the marks, which
were fixed before any build, and the counts behind them. It fits nothing and changes
no figure. ``main`` reads the files named on its command line and writes one JSON
file. It finds no build by itself.

Figures for fewer than ``SMALLEST_GROUP`` surveyed people are withheld, unless
``--internal`` asks for everything. Every verdict is worked out on the full figures.

Employees and residents come in ``rates``, the rows that be.facts.precal compiled, so
no count of employees is typed here. The published shares are typed, each with its
source.

Run it from the repository root: python -m tools.report_be_jobs.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from tools.build_be_transport_graph import (
    FARM,
    JOB_BARRED,
    JOB_CLASS,
    JOB_FLAG,
    JOB_FLAGS,
    JOB_POOL,
    JOB_RUNS,
    NONFARM,
    PAY,
    REGIONS,
    UNEMPLOYMENT_FLAG,
)
from tools.generate_be_target_references import (
    JOB_AGES,
    JOB_QUARTERS,
    JOB_SEXES,
    job_employees_name,
    job_residents_name,
)
from tools.report_be_work_income import SELF_EMPLOYED, one_per_person

NOT_MEASURED = "not measured"
WITHHELD = "withheld"
#: Figures for 1 to 999 surveyed people are withheld. It counts rows, not weights.
SMALLEST_GROUP = 1_000
INTERNAL_NOTICE = "Internal: not for publication"
WITHHELD_NOTICE = (
    f"Figures for 1 to {SMALLEST_GROUP - 1} surveyed people are withheld. So are "
    "figures that would give one of those back by subtraction. A percentage counts as "
    "a figure for the people in it and for the people left out of it. The verdicts "
    "use the full figures."
)
MERGED, RANDOM = JOB_RUNS
AGES = [age for age, *_ in JOB_AGES]
#: The names of the 72 cells, in the job step's order.
CELLS = [
    f"{region.lower()}__{sex}__{age}"
    for region, sex, age in product(REGIONS, JOB_SEXES, AGES)
]
#: The codes that both control runs merge into code 1.
MERGED_CODES = (2, 3, 4)
#: The codes of people who have a job and no US pay.
LAST_RESORT = (5, 6, 7, 8)
#: Rows of other survey years may lack the pointer to an unmarried partner.
MOTHER_YEARS = (2024, 2025)
HIGH_DAILY_PAY = 200
TABLE_6 = "ONSS table 6, average of the four quarter ends of 2025"
TABLE_17 = "ONSS table 17, 31 March 2025, employees with a known daily pay class"
#: The marks, fixed before any build. Never loosen, round or drop one.
MARKS = {
    "A": {
        "label": "People with a job in each cell",
        "weights": "starting",
        "unit": "people",
        "passes_if": "The miss is at most the weight of the cell's heaviest person",
        "if_it_misses": "Stop: a fault in the code",
        "source": f"The cell's rate times its people: {TABLE_6}, over Statbel's "
        "residents on 1 January 2025",
    },
    "B": {
        "label": "Employees in the country, by region and by sex",
        "weights": "calibrated",
        "unit": "people, with the distance and the limit in percent",
        "passes_if": "Within 2% for the country, 3% for each region, 2% for each sex",
        "if_it_misses": "Report. The next version may fit three regional rows",
        "source": TABLE_6,
    },
    "C": {
        "label": "Employees by age band, both sexes together, and at 65 and over",
        "weights": "calibrated",
        "unit": "people, with the distance and the limit in percent",
        "passes_if": "Within 5%",
        "if_it_misses": "Report",
        "source": TABLE_6,
    },
    "D": {
        "label": "The last resort: people without US pay among people with a job",
        "weights": "starting and calibrated",
        "unit": "percent",
        "passes_if": "At most 2% overall and 10% in any cell, at both sets of weights",
        "if_it_misses": "Report: the classes need another look",
        "source": None,
    },
    "E": {
        "label": "Pay together with unemployment benefit, or that benefit with a "
        "pension",
        "passes_if": "Nobody",
        "if_it_misses": "Stop",
        "source": None,
        "note": "Not measured until the unemployment and pension steps exist.",
    },
    "F": {
        "label": "Every US dollar doubled",
        "passes_if": "Same people with jobs, same euros",
        "if_it_misses": "Stop",
        "source": None,
        "note": "A test holds this, not the report: "
        "test_doubling_every_us_dollar_changes_nothing in test_be_jobs.py.",
    },
    "G": {
        "label": "The share who work: lone less partnered mothers of 25 to 49, in "
        "households of 2024 and 2025",
        "weights": "calibrated",
        "unit": "percent, with the distance and the limit in points",
        "passes_if": "The gap is within 7 points of Belgium's",
        "if_it_misses": "The step isn't ready for a full-size run: mothers need rates "
        "of their own first",
        "source": "Eurostat lfst_hheredty, 2025",
    },
    "H": {
        "label": "People of 18 to 59 in homes where nobody works",
        "weights": "calibrated",
        "unit": "percent, with the distance in points",
        "passes_if": None,
        "if_it_misses": None,
        "source": "Eurostat lfsi_jhh_a, 2025",
        "note": "No limit, so no verdict. The model's 'works' is narrower than the "
        "survey's.",
    },
    "I": {
        "label": "Employees at EUR 200 a day or more, by sex",
        "weights": "calibrated",
        "unit": "percent, with the distance and the limit in points",
        "passes_if": "Within 5 points for men and for women",
        "if_it_misses": "The next version ranks pay within each sex. This mark then "
        "stops being a test. J remains",
        "source": TABLE_17,
    },
    "J": {
        "label": "Employees at EUR 200 a day or more, by age",
        "weights": "calibrated",
        "unit": "percent, with the distance and the limit in points",
        "passes_if": "Within 5 points for each age group",
        "if_it_misses": "Report",
        "source": TABLE_17,
    },
}
#: Published percentages for G to J, each with its limit in points, if it has one.
PUBLISHED = {
    "G": {
        "lone_less_partnered": (-14.5, 7),
        "lone": (67.0, None),
        "partnered": (81.5, None),
    },
    "H": {"18_to_59": (10.8, None)},
    "I": {"male": (34.7, 5), "female": (34.1, 5)},
    "J": {"under_30": (8.3, 5), "30_to_49": (36.5, 5), "50_to_64": (47.9, 5)},
}
#: Mark B's limits, in percent.
EMPLOYEE_LIMITS = {
    "country": 2,
    **{region.lower(): 3 for region in REGIONS},
    **dict.fromkeys(JOB_SEXES, 2),
}
FIRST_CLASS = (
    "In {count} of 72 cells the first class alone fills the cell. There the US answers "
    "decide little: a random number chooses among people who all had a job at the US "
    "interview."
)
AIMED_AT = (
    "The counts match because the draw aims at them. That is not evidence for the rule."
)
SAME_ORDER = (
    "Merging the first four classes gives the same G, I and J, to 0.1 point. So the "
    "order adds nothing we can measure."
)
LIMITS = (
    "ONSS's employees don't include people who work across the border, staff of "
    "international bodies or students with a student contract. Employees with an "
    "unknown address are left out too.",
    "Residents are counted on 1 January 2025 and employees over the year.",
)


def _line(name, model, published, distance, limit):
    """One figure beside the published one. No limit means no verdict."""
    if model is None:
        verdict = NOT_MEASURED
    elif limit is None:
        verdict = None
    else:
        verdict = "pass" if distance <= limit else "miss"
    return {
        "name": name,
        "model": model,
        "published": published,
        "distance": distance,
        "limit": limit,
        "verdict": verdict,
    }


def _verdict(lines):
    """One verdict for several lines. A line that nobody measured never passes."""
    found = {line["verdict"] for line in lines} - {None}
    if "miss" in found:
        return "miss"
    if NOT_MEASURED in found or not lines:
        return NOT_MEASURED
    return "pass" if found else None


def _share(counted, among, weights):
    """The weighted percentage of ``among`` who are ``counted``. None if nobody is."""
    whole = weights[among].sum()
    return float(100 * weights[among & counted].sum() / whole) if whole else None


def _published_counts(rates):
    """Employees, averaged over the four quarters, and residents, for each cell."""
    counts = []
    for region, sex, age in product(REGIONS, JOB_SEXES, AGES):
        names = [job_employees_name(region, sex, age, q) for q in JOB_QUARTERS]
        names.append(job_residents_name(region, sex, age))
        if missing := [name for name in names if name not in rates]:
            raise ValueError(f"The rates lack {missing}.")
        *quarters, residents = (float(rates[name]) for name in names)
        counts.append((sum(quarters) / len(quarters), residents))
    shape = len(REGIONS), len(JOB_SEXES), len(JOB_AGES)
    return (np.reshape(column, shape) for column in zip(*counts, strict=True))


def _people(person, run):
    """What the marks read of one run. Refuse a table that the step left unfinished."""
    count = len(person)

    def numbers(name, signed=False):
        return one_per_person(name, person[name], count, signed=signed)

    if JOB_FLAG not in person:
        raise ValueError(f"The {run} table has no {JOB_FLAG}.")
    job, pay = numbers(JOB_FLAG) == 1, numbers(PAY[1])
    for wrong, what in (
        (job & (pay == 0), "a Belgian job without pay"),
        (~job & (pay > 0), "pay without a Belgian job"),
    ):
        if wrong.any():
            raise ValueError(f"In the {run} table, {wrong.sum()} people have {what}.")
    region = pd.Index(REGIONS).get_indexer(person["region_nuts1"])
    sex = pd.Index(list(JOB_SEXES)).get_indexer(person["sex"])
    if (region < 0).any() or (sex < 0).any():
        raise ValueError(f"The {run} table holds an unknown region or sex.")
    age = numbers("age")
    nonfarm, farm = numbers(NONFARM[1], signed=True), numbers(FARM[1], signed=True)
    first_ages = [first for _, _, first, _, _ in JOB_AGES]
    band = np.searchsorted(first_ages, age, side="right") - 1
    code = numbers(JOB_CLASS)
    return SimpleNamespace(
        job=job,
        pay=pay,
        works=job | (nonfarm != 0) | (farm != 0),
        earned=pay + nonfarm + farm,
        loss=(nonfarm < 0) | (farm < 0),
        code=code,
        last_resort=np.isin(code, LAST_RESORT),
        region=region,
        sex=sex,
        age=age,
        # Nobody under 15 is in a cell.
        in_cell=band >= 0,
        cell=(region * len(JOB_SEXES) + sex) * len(AGES) + band,
    )


def _homes(person, household):
    """Each person's row in the household table."""
    ids = pd.Index(household["household_id"])
    home = ids.get_indexer(person["person_household_id"]) if ids.is_unique else None
    if home is None or (home < 0).any():
        raise ValueError("The household table must hold each person's household once.")
    return home


def _mothers(person, household, home, people):
    """Women of 25 to 49 whom somebody under 18 in their household names as a parent.

    Only households of the years in ``MOTHER_YEARS`` count. The year is the first item
    of ``source_household_id``, such as ``[["int","2024"],["int","101"]]``.
    """
    house, child = "person_household_id", people.age < 18
    named = pd.concat(
        person.loc[child, [house, parent]].set_axis([house, "person_id"], axis=1)
        for parent in ("parent_1_person_id", "parent_2_person_id")
    ).dropna()
    parents, everyone = (
        pd.MultiIndex.from_frame(table[[house, "person_id"]].astype("int64"))
        for table in (named, person)
    )
    years = [int(json.loads(text)[0][1]) for text in household["source_household_id"]]
    return (
        (people.sex == list(JOB_SEXES).index("female"))
        & (people.age >= 25)
        & (people.age <= 49)
        & everyone.isin(parents)
        & np.isin(years, MOTHER_YEARS)[home]
    )


def _share_groups(person, household, home, people, high_pay):
    """Who is counted, and among whom, for each percentage of G to J.

    G's gap is the difference between its two percentages, so it isn't here.
    """
    job, age = people.job, people.age
    mother = _mothers(person, household, home, people)
    partnered = person["partner_person_id"].notna().to_numpy()
    idle = np.bincount(home, people.works, minlength=len(household)) == 0
    high = people.pay >= high_pay
    return {
        "G": {
            "lone": (people.works, mother & ~partnered),
            "partnered": (people.works, mother & partnered),
        },
        "H": {"18_to_59": (idle[home], (age >= 18) & (age <= 59))},
        "I": {
            name: (high, job & (people.sex == place))
            for place, name in enumerate(JOB_SEXES)
        },
        "J": {
            "under_30": (high, job & (age < 30)),
            "30_to_49": (high, job & (age >= 30) & (age < 50)),
            "50_to_64": (high, job & (age >= 50) & (age < 65)),
        },
    }


def _shares(groups, weights):
    """The model's percentages for G to J, by the names in ``PUBLISHED``."""
    shares = {
        mark: {name: _share(*pair, weights) for name, pair in pairs.items()}
        for mark, pairs in groups.items()
    }
    lone, paired = shares["G"]["lone"], shares["G"]["partnered"]
    gap = None if None in (lone, paired) else lone - paired
    return {**shares, "G": {"lone_less_partnered": gap, **shares["G"]}}


def _share_lines(published, shares):
    return [
        _line(
            name,
            shares[name],
            figure,
            None if shares[name] is None else abs(shares[name] - figure),
            limit,
        )
        for name, (figure, limit) in published.items()
    ]


def _by_cell(people, values):
    """The sum of ``values`` in each of the 72 cells."""
    inside = people.in_cell
    return np.bincount(people.cell[inside], values[inside], minlength=len(CELLS))


def _mark_a(people, weights, rates):
    """Each cell: who has a job, beside its rate times everybody.

    A cell that holds nobody has a line without figures, which nobody measured.
    """
    heaviest = np.zeros(len(CELLS))
    np.maximum.at(heaviest, people.cell[people.in_cell], weights[people.in_cell])
    found = _by_cell(people, weights * people.job)
    wanted = rates.ravel() * _by_cell(people, weights)
    rows = zip(CELLS, found, wanted, heaviest, strict=True)
    return [
        _line(name, float(got), float(aim), float(abs(got - aim)), float(limit))
        if limit > 0
        else _line(name, None, None, None, None)
        for name, got, aim, limit in rows
    ]


def _count_lines(names, models, published, limits):
    """Counts of employees. The distance and the limit are percentages."""
    rows = zip(names, models, published, limits, strict=True)
    return [
        _line(name, float(model), float(count), float(100 * abs(model / count - 1)), at)
        for name, model, count, at in rows
    ]


def _mark_b(people, weights, employees):
    held = weights * people.job
    models = [
        held.sum(),
        *np.bincount(people.region, held, minlength=len(REGIONS)),
        *np.bincount(people.sex, held, minlength=len(JOB_SEXES)),
    ]
    published = [
        employees.sum(),
        *employees.sum(axis=(1, 2)),
        *employees.sum(axis=(0, 2)),
    ]
    return _count_lines(EMPLOYEE_LIMITS, models, published, EMPLOYEE_LIMITS.values())


def _mark_c(people, weights, employees):
    held = _by_cell(people, weights * people.job).reshape(employees.shape)
    models, published = held.sum(axis=(0, 1)), employees.sum(axis=(0, 1))
    old = [first >= 65 for _, _, first, _, _ in JOB_AGES]
    return _count_lines(
        [*AGES, "65_and_over"],
        [*models, models[old].sum()],
        [*published, published[old].sum()],
        [5] * (len(AGES) + 1),
    )


def _mark_d(people, weights_by_name):
    """People without US pay among people with a job, overall and in the worst cell."""
    lines = []
    for name, weights in weights_by_name.items():
        overall = _share(people.last_resort, people.job, weights)
        lines.append(_line(f"overall, {name} weights", overall, None, overall, 2))
        jobs = _by_cell(people, weights * people.job)
        last = _by_cell(people, weights * (people.job & people.last_resort))
        shares = 100 * np.divide(last, jobs, out=np.zeros(len(CELLS)), where=jobs > 0)
        worst = int(shares.argmax())
        share = float(shares[worst])
        lines.append(
            _line(
                f"highest cell, {CELLS[worst]}, {name} weights", share, None, share, 10
            )
        )
    return lines


def _marks(people, groups, weights, counts, run):
    """Every mark of one run: its lines and one verdict."""
    employees, residents = counts
    calibrated = weights["calibrated"]
    before, after = (
        _shares(groups, values) for values in (weights["starting"], calibrated)
    )
    lines = {
        "A": _mark_a(people, weights["starting"], employees / residents),
        "B": _mark_b(people, calibrated, employees),
        "C": _mark_c(people, calibrated, employees),
        # Everybody who may have a job has code 1 in this run.
        "D": [] if run == RANDOM else _mark_d(people, weights),
        "E": [],
        "F": [],
        **{name: _share_lines(rows, after[name]) for name, rows in PUBLISHED.items()},
    }
    return {
        name: {
            "verdict": _verdict(rows),
            "lines": rows,
            **({"at_starting_weights": before[name]} if name in before else {}),
        }
        for name, rows in lines.items()
    }


def _limited(marks, mark):
    """The lines of one mark that have a limit."""
    return [line for line in marks[mark]["lines"] if line["limit"] is not None]


def _against_random(runs):
    """Whether the rule is closer than chance on G, I and J. Equal is a miss."""

    def farthest(run, mark):
        found = [line["distance"] for line in _limited(runs[run], mark)]
        return None if None in found else max(found)

    lines = {}
    for mark in "GIJ":
        main, chance = farthest("main", mark), farthest(RANDOM, mark)
        if None in (main, chance):
            verdict = NOT_MEASURED
        else:
            verdict = "pass" if main < chance else "miss"
        lines[mark] = {"main": main, RANDOM: chance, "verdict": verdict}
    return {
        "label": "The largest distance from the published figures, in points. The main "
        f"run's must be smaller than the {RANDOM} run's on G, I and J",
        "verdict": _verdict(lines.values()),
        "marks": lines,
    }


def _order(runs):
    """How far the merged classes move G, I and J, and what it means if they don't."""
    gaps = [
        None
        if None in (one["model"], other["model"])
        else one["model"] - other["model"]
        for mark in "GIJ"
        for one, other in zip(
            runs["main"][mark]["lines"], runs[MERGED][mark]["lines"], strict=True
        )
        if one["limit"] is not None
    ]
    largest = None if None in gaps else max(map(abs, gaps))
    return {
        "label": f"The largest difference between the main run and {MERGED} on G, I and "
        "J, in points",
        "largest_difference": largest,
        "note": SAME_ORDER if largest is not None and largest <= 0.1 else None,
    }


def _check_receipt(receipt, rates, people, weights):
    """Refuse a receipt of another run, other rates or other weights."""
    rows = receipt["cells"]
    if [row["cell"] for row in rows] != CELLS:
        raise ValueError("The receipt must hold the job step's 72 cells, in order.")
    for name, values in (
        ("rate", rates.ravel()),
        ("got", _by_cell(people, weights * people.job)),
    ):
        if not np.allclose([row[name] for row in rows], values, rtol=1e-6, atol=1e-6):
            raise ValueError(
                f"The receipt's {name} doesn't fit the rates and the main table at "
                "starting weights. Is it from another run?"
            )


def _members(person, people):
    """Who is in each group that no mark shows."""

    def numbers(name):
        return one_per_person(name, person[name], len(person))

    had_pay, nonfarm, farm = (numbers(flag) == 1 for flag in JOB_FLAGS)
    contributions = numbers(SELF_EMPLOYED)
    lost = had_pay & ~people.job
    # Somebody with a loss who owes nothing isn't one of them.
    above = (contributions > 0) & (contributions > people.earned)
    barred = numbers(JOB_POOL) == JOB_BARRED
    return {
        "lost": lost,
        "lost_with_profit": lost & (nonfarm | farm),
        "above": above,
        "loss": people.loss & ~had_pay & ~barred,
    }


def _groups(person, people, members, weights):
    """People whom the step moves in ways that no mark shows, and their pay."""

    def total(mask, values=1.0):
        return float((weights * values)[mask].sum())

    contributions = one_per_person(SELF_EMPLOYED, person[SELF_EMPLOYED], len(person))
    by_region = {
        name: people.job & (people.region == place)
        for place, name in enumerate(REGIONS)
    }
    return {
        "us_pay_without_a_belgian_job": {
            "label": "People with US pay and no Belgian job",
            "people": total(members["lost"]),
            "with_self_employment_profit": total(members["lost_with_profit"]),
            "note": "The rules now treat that profit as their main activity.",
        },
        "contributions_above_earnings": {
            "label": "People who owe more in self-employed contributions than all they "
            "earn: mapped pay plus self-employment income",
            "people": total(members["above"]),
            "contributions": total(members["above"], contributions),
            "note": "The total of self-employed contributions can't be read without "
            "this.",
        },
        "loss_and_not_barred": {
            "label": "People with a loss from self-employment and no US pay who weren't "
            "barred",
            "people": total(members["loss"]),
        },
        "pay": {
            "label": "compared, never fitted",
            "mean_by_region": {
                name: total(mask, people.pay) / total(mask) if total(mask) else None
                for name, mask in by_region.items()
            },
            "total": total(people.job, people.pay),
        },
    }


def _with_small(groups):
    """The groups, and the small ones together: a subtraction may give their sum."""
    small = [group for group in groups if 0 < group.sum() < SMALLEST_GROUP]
    return [*groups, np.logical_or.reduce(small)] if small else groups


def _figures(report, people, shares, members, weights):
    """Each figure in the report, the most useful first.

    Gives a measure, the dictionary that holds the figure, its keys there, and the
    people behind it. Only figures of one measure can be subtracted from each other.
    Without a dictionary, the groups are in no figure of their own, but a subtraction
    could still give them.
    """

    def split(counted, among):
        return [among & counted, among & ~counted]

    def percentages(one, run):
        """D, and G to J, at both weights."""
        marks = {name: mark["runs"][run] for name, mark in report["marks"].items()}
        for line in marks["D"]["lines"]:
            *_, cell, name = ["", *line["name"].split(", ")]
            among = one.job
            if cell in CELLS:
                among = among & one.in_cell & (one.cell == CELLS.index(cell))
            measure = name.removesuffix(" weights")
            yield measure, line, ("model", "distance"), split(one.last_resort, among)
        for mark, pairs in shares[run].items():
            who = {name: split(*pair) for name, pair in pairs.items()}
            if mark == "G":
                who["lone_less_partnered"] = [*who["lone"], *who["partnered"]]
            for line in marks[mark]["lines"]:
                yield "calibrated", line, ("model", "distance"), who[line["name"]]
            before = marks[mark]["at_starting_weights"]
            for name in before:
                yield "starting", before, (name,), who[name]
        # I less J leaves the people of 65 and over.
        high, _ = shares[run]["I"]["male"]
        for measure in weights:
            yield measure, None, (), split(high, one.job & (one.age >= 65))

    def cells(one, run):
        """Mark A, and the count of each cell."""
        for place, line in enumerate(report["marks"]["A"]["runs"][run]["lines"]):
            cell = one.in_cell & (one.cell == place)
            if not cell.any():
                continue
            job, rest = split(one.job, cell)
            heaviest = np.zeros(len(cell), dtype=bool)
            heaviest[np.where(cell, weights["starting"], -1).argmax()] = True
            yield "starting", line, ("published",), [cell]
            yield "starting", line, ("model", "distance"), [job, cell]
            yield "starting", line, ("limit",), [heaviest]
            yield "starting", None, (), [rest]
            if run == "main":
                yield "starting", report["cells"][place], ("wanted",), [cell]
                yield "starting", report["cells"][place], ("got",), [job]

    def classes(one):
        for place, row in enumerate(report["cells"]):
            cell = one.in_cell & (one.cell == place)
            if not cell.any():
                continue
            available = [cell & (one.code == item["class"]) for item in row["classes"]]
            taken = [group & one.job for group in available]
            for key, found in (("available", available), ("taken", taken)):
                for item, group in zip(row["classes"], found, strict=True):
                    yield "starting", item, (key,), [group]
            barred = cell & ~np.logical_or.reduce(available)
            left = [group & ~one.job for group in available]
            for parts in ([*available, barred], taken, left):
                yield "starting", None, (), _with_small(parts)

    def employees(one, run):
        """Marks B and C."""
        regions = [one.job & (one.region == place) for place in range(len(REGIONS))]
        sexes = [one.job & (one.sex == place) for place in range(len(JOB_SEXES))]
        band = one.cell % len(AGES)
        bands = [one.job & one.in_cell & (band == at) for at in range(len(AGES))]
        found = {
            "B": [one.job, *regions, *sexes],
            "C": [*bands, one.job & (one.age >= 65)],
        }
        for mark, who in found.items():
            lines = report["marks"][mark]["runs"][run]["lines"]
            for line, group in zip(lines, who, strict=True):
                yield "calibrated", line, ("model", "distance"), [group]
        for parts in (regions, sexes, bands):
            yield "calibrated", None, (), _with_small(parts)

    def others(one):
        """The groups that no mark shows."""
        found = report["groups"]
        lost = found["us_pay_without_a_belgian_job"]
        profit = "with_self_employment_profit"
        yield "calibrated", lost, ("people",), [members["lost"]]
        yield "calibrated", lost, (profit,), [members["lost_with_profit"]]
        rest = members["lost"] & ~members["lost_with_profit"]
        yield "calibrated", None, (), [rest]
        above = found["contributions_above_earnings"]
        yield "calibrated", above, ("people",), [members["above"]]
        yield "contributions", above, ("contributions",), [members["above"]]
        loss = found["loss_and_not_barred"]
        yield "calibrated", loss, ("people",), [members["loss"]]
        yield "pay", found["pay"], ("total",), [one.job]
        regions = [one.job & (one.region == place) for place in range(len(REGIONS))]
        for name, group in zip(REGIONS, regions, strict=True):
            yield "pay", found["pay"]["mean_by_region"], (name,), [group]
        yield "pay", None, (), _with_small(regions)

    main = people["main"]
    yield from cells(main, "main")
    yield from employees(main, "main")
    yield from others(main)
    yield from percentages(main, "main")
    yield from classes(main)
    for run in JOB_RUNS:
        if run in people:
            yield from cells(people[run], run)
            yield from employees(people[run], run)
            yield from percentages(people[run], run)


def _withhold(figures, count):
    """Write ``WITHHELD`` over figures for small groups, and over those that give one.

    Take the figures in turn. One is shown if none of its groups is small and if no sum
    or difference of what is shown so far, with it, equals a small group.
    """
    measures = defaultdict(list)
    for measure, holder, keys, groups in figures:
        who = [np.flatnonzero(group) for group in groups if group.any()]
        measures[measure].append((holder, keys, who))
    for entries in measures.values():
        groups = [group for *_, who in entries for group in who]
        if not groups:
            continue
        ends = np.cumsum([0, *map(len, groups)])
        table = csr_matrix(
            (np.ones(ends[-1]), np.concatenate(groups), ends), (len(groups), count)
        )
        # The people whom each two groups share. Showing a group takes out of ``left``
        # all that it explains (a Cholesky step). A group that is wholly explained has
        # nothing left on the diagonal, so what is shown gives it.
        left = (table @ table.T).toarray()
        small = left.diagonal() < SMALLEST_GROUP
        nothing = 1e-6
        start = 0
        for holder, keys, who in entries:
            places = np.arange(start, start + len(who))
            start += len(who)
            if holder is None:
                continue
            hide, undo = small[places].any(), []
            for place in () if hide else places:
                own = left[place, place]
                if own <= nothing:
                    continue
                near = np.flatnonzero(left[place])
                block, row = np.ix_(near, near), left[place, near]
                undo.append((block, left[block]))
                left[block] -= np.outer(row, row) / own
                if (small[near] & (left[near, near] <= nothing)).any():
                    hide = True
                    break
            if hide:
                for block, before in reversed(undo):
                    left[block] = before
                for key in keys:
                    if holder[key] is not None:
                        holder[key] = WITHHELD


def _withhold_comparisons(report, runs):
    """Withhold each comparison of runs that rests on a withheld line."""

    def hidden(run, mark):
        return any(line["model"] == WITHHELD for line in _limited(runs[run], mark))

    for mark, line in report["against_random"]["marks"].items():
        for run in ("main", RANDOM):
            if hidden(run, mark):
                line[run] = WITHHELD
    if any(hidden(run, mark) for run in ("main", MERGED) for mark in "GIJ"):
        # The note says how near the two runs are, so it goes too.
        report["order"].update(largest_difference=WITHHELD, note=WITHHELD)


def jobs_report(
    person,
    household,
    *,
    starting,
    calibrated,
    rates,
    receipt,
    controls,
    annual_factor,
    internal=False,
):
    """One dictionary: marks, counts and labels. Writes nothing.

    ``person`` and ``household`` are the tables on be.family_benefits. ``starting``
    and ``calibrated`` are each person's weight before and after calibration, in the
    table's order. ``rates`` holds the name and value of each of the 360 rows, and
    ``receipt`` is be.jobs.choose's. ``controls`` holds the same person columns from
    each control run, by its name, or is None. The report uses the main run's
    weights for both controls. Their own weights match while the unemployment
    step is off and can differ when it is on.
    Figures for small groups are withheld, unless the report is ``internal``.
    """
    count = len(person)
    weights = {
        "starting": one_per_person("The starting weights", starting, count),
        "calibrated": one_per_person("The calibrated weights", calibrated, count),
    }
    if controls is not None and set(controls) != set(JOB_RUNS):
        raise ValueError(
            f"The controls must be both {' and '.join(JOB_RUNS)}, or None."
        )
    tables = {"main": person, **(controls or {})}
    for run, table in tables.items():
        if not np.array_equal(table["person_id"], person["person_id"]):
            raise ValueError(f"The {run} table holds other people or another order.")
    if not person["person_id"].is_unique:
        raise ValueError("The person table holds somebody twice.")
    counts = tuple(_published_counts(rates))
    people = {run: _people(table, run) for run, table in tables.items()}
    for run in people.keys() - {"main"}:
        if np.isin(people[run].code, MERGED_CODES).any():
            raise ValueError(
                f"The {run} table has codes 2 to 4, which that run never gives. Is it "
                "the main run's?"
            )
    if controls is not None and people[RANDOM].last_resort.any():
        raise ValueError(
            f"The {RANDOM} table has codes 5 to 8, which that run never gives. Are the "
            "two controls swapped?"
        )
    _check_receipt(receipt, counts[0] / counts[1], people["main"], weights["starting"])
    home = _homes(person, household)
    high_pay = float(HIGH_DAILY_PAY * Fraction(str(annual_factor)))
    shares = {
        run: _share_groups(table, household, home, people[run], high_pay)
        for run, table in tables.items()
    }
    runs = {
        run: _marks(people[run], shares[run], weights, counts, run) for run in tables
    }
    holds_people = _by_cell(people["main"], weights["starting"]) > 0
    first = [
        (item["available"], row["wanted"])
        for row, held in zip(receipt["cells"], holds_people, strict=True)
        for item in row["classes"]
        if held and item["class"] == 1
    ]
    members = _members(person, people["main"])
    report = {
        "notice": INTERNAL_NOTICE if internal else WITHHELD_NOTICE,
        "marks": {
            name: {**mark, "runs": {run: marks[name] for run, marks in runs.items()}}
            for name, mark in MARKS.items()
        },
        "against_random": None if controls is None else _against_random(runs),
        "order": None if controls is None else _order(runs),
        "first_class": FIRST_CLASS.format(
            count=sum(available >= wanted for available, wanted in first)
        ),
        "aimed_at": AIMED_AT,
        "cells": [
            {
                **{name: row[name] for name in ("cell", "rate", "wanted", "got")},
                "classes": [
                    {name: item[name] for name in ("class", "available", "taken")}
                    for item in row["classes"]
                ],
            }
            for row in receipt["cells"]
        ],
        "groups": _groups(person, people["main"], members, weights["calibrated"]),
        "limits_of_the_count": list(LIMITS),
    }
    if controls is not None and UNEMPLOYMENT_FLAG in person:
        report["limits_of_the_count"].append(
            "This report uses the main run's starting and calibrated weights for "
            "both controls. With the unemployment step on, the controls' own "
            "calibrated weights can differ."
        )
    if not internal:
        _withhold(_figures(report, people, shares, members, weights), count)
        if controls is not None:
            _withhold_comparisons(report, runs)
    return report


def weights_in_order(person, table):
    """Each person's two weights, in the person table's order."""
    ids = pd.Index(table["person_id"])
    if not ids.is_unique:
        raise ValueError("The weights name somebody twice.")
    if missing := set(person["person_id"]).symmetric_difference(ids):
        raise ValueError(
            f"The weights and the person table differ in {len(missing)} people."
        )
    found = table.iloc[ids.get_indexer(person["person_id"])]
    return found["starting"].to_numpy(), found["calibrated"].to_numpy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name, text in {
        "--person": "Parquet: the person table on be.family_benefits",
        "--household": "Parquet: the household table on be.family_benefits",
        "--weights": "Parquet: person_id, starting and calibrated",
        "--rates": "JSON: the name and value of each of the 360 job rows",
        "--receipt": "JSON: be.jobs.choose's receipt",
        "--earnings-bands": "JSON: earnings_bands.json, for its annual factor",
    }.items():
        parser.add_argument(name, type=Path, required=True, help=text)
    for run in JOB_RUNS:
        parser.add_argument(
            f"--{run.replace('_', '-')}",
            type=Path,
            help=f"Parquet: the person table of the {run} run. Give both or neither",
        )
    parser.add_argument(
        "--internal",
        action="store_true",
        help=f"Write every figure, also those for fewer than {SMALLEST_GROUP} surveyed "
        "people. The file then isn't for publication",
    )
    parser.add_argument("--out", type=Path, required=True, help="JSON: a new file")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"{args.out} exists already.")
    controls = {run: path for run in JOB_RUNS if (path := getattr(args, run))}
    if len(controls) == 1:
        parser.error("Give both control runs or neither.")
    person = pd.read_parquet(args.person)
    starting, calibrated = weights_in_order(person, pd.read_parquet(args.weights))
    report = jobs_report(
        person,
        pd.read_parquet(args.household),
        starting=starting,
        calibrated=calibrated,
        rates=json.loads(args.rates.read_text()),
        receipt=json.loads(args.receipt.read_text()),
        controls={run: pd.read_parquet(path) for run, path in controls.items()} or None,
        annual_factor=json.loads(args.earnings_bands.read_text())["annual_factor"],
        internal=args.internal,
    )
    # Mode "x" also refuses a file that appeared since the first check.
    with args.out.open("x") as out:
        out.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
