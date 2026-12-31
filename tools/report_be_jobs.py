#!/usr/bin/env python3
"""Put Belgium's job step beside the published figures.

``jobs_report`` takes finished tables and returns one dictionary: the marks, which
include three aims for mothers under the split rule. After the P20 result, published
evidence changed the plan for P, P20 and R. Only the split rule reads R and the two
new tests. They give verdicts only, even inside the project.
``main`` reads the files named on its command line and writes one JSON
file. It finds no build by itself.

Other figures for fewer than ``SMALLEST_GROUP`` surveyed people are withheld, unless
``--internal`` asks for them. Every verdict is worked out on the full figures.
While the build says who is self-employed, a public report holds verdicts only.

Employees and residents come in ``rates``, the rows that be.facts.precal compiled, so
no count of employees is typed here. The published shares are typed, each with its
source.

A build may also say who is self-employed as main work. The caller gives that state,
``who``, ``income`` or ``off``, and the tables are checked against it. With ``who`` somebody works
who has a Belgian job or that flag, and US profits say nothing about work. The marks,
their kinds and the exact groups are in ``WHO_MARKS`` and ``_who_people``. The report
repeats all three draws. The build's own streams must give the build's own people, and
other streams serve P20 and chance. The amounts of self-employment aren't read here:
the graph stops at one that isn't zero, and the income report checks them again.

Run it from the repository root: python -m tools.report_be_jobs.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from microcosm.build.stochastic_assignment import keyed_tie_order
from microcosm.build.transport.ordered_take_up import _cell_masks, _nearest_run
from microcosm.build.transport.receipt_contract import (
    RECEIPT_RELATIVE_TOLERANCE,
    receipt_draw_key,
)
from microcosm.frame.concepts import derive_take_up_draws
from tools import generate_be_target_references as generator
from tools.build_be_transport_graph import (
    FARM,
    FIRST_ADULT_AGE,
    FIRST_GROUP,
    FIRST_JOB_CLASS,
    FIRST_JOB_FLAG,
    FIRST_JOB_STREAM,
    GROSS_INCOME,
    JOB_BARRED,
    JOB_CLASS,
    JOB_FIRST_AGE,
    JOB_FLAG,
    JOB_FLAGS,
    JOB_ORDER,
    JOB_ORDER_BARRED,
    JOB_POOL,
    JOB_RUNS,
    JOB_STREAM,
    JOBSEEKER_FLAG,
    MAIN_WORK_BARRED,
    MAIN_WORK_CLASS,
    MAIN_WORK_FLAG,
    MAIN_WORK_POOL,
    MAIN_WORK_STREAM,
    NO_GROUP,
    NONFARM,
    OTHER_FLAG,
    PAY,
    PROFIT_CENTS,
    RECEIVES_PENSION,
    REGIONS,
    SELF_INCOME,
    SELF_OFF,
    SELF_WHO,
    SIDE_WORK_FLAG,
    UNEMPLOYMENT_FLAG,
    WOMEN_FIRST_AGE,
    WOMEN_GROUP,
    WOMEN_LAST_AGE,
    check_first_draw_jobs,
    first_draw_groups,
    first_group_column,
    first_job_assignment,
    job_assignment,
    job_cells,
    job_pool_expression,
    main_work_assignment,
    main_work_cells,
    women_group_code,
    women_job_cells,
)
from tools.generate_be_target_references import (
    JOB_AGES,
    JOB_QUARTERS,
    JOB_SEXES,
    WOMEN_EMPLOYEES_CONTRACT,
    WOMEN_RESIDENTS_CONTRACT,
    job_employees_name,
    job_residents_name,
)
from tools.report_be_work_income import (
    EACH,
    SELF_EMPLOYED,
    VERDICTS_NOTICE,
    one_per_person,
    public_copy,
    self_employment_step,
    within,
)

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
#: The answers that give a work class.
POOL_COLUMNS = (
    "age",
    "enrolled_full_time",
    "usual_weekly_hours",
    "labour_force_status",
    "weeks_looking_for_work",
    *JOB_FLAGS,
)
#: What the job step reads or a mark counts, and no run of it changes.
DONOR_COLUMNS = (
    *POOL_COLUMNS,
    "person_household_id",
    "region_nuts1",
    "sex",
    "partner_person_id",
    "parent_1_person_id",
    "parent_2_person_id",
    "take_up_seed",
    NONFARM[1],
    FARM[1],
)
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
#: The marks that are the gap between two percentages: its name and theirs.
GAPS = {
    "G": ("lone_less_partnered", "lone", "partnered"),
    "P": ("youngest_0_to_5_less_12_to_17", "youngest_0_to_5", "youngest_12_to_17"),
    "Q": ("with_a_child_less_without", "with_a_child", "without_a_child"),
    "T": ("with_a_child_less_without", "with_a_child", "without_a_child"),
}
#: The marks that a control run can be compared on.
COMPARED, WHO_COMPARED = "GIJ", "IJ"

# ---------------------------------------------------------------------------
# While the build says who is self-employed as main work
# ---------------------------------------------------------------------------

#: An aim is a figure that the draws or the fit read, so a pass is no evidence for the
#: rule. A test is a figure that nothing read. A check finds faults or describes.
AIM, TEST, CHECK = "aim", "test", "check"
#: What the person table must also hold then.
WHO_COLUMNS = (
    "take_up_seed",
    "labour_force_status",
    "enrolled_full_time",
    WOMEN_GROUP,
    FIRST_JOB_FLAG,
    FIRST_JOB_CLASS,
    JOB_ORDER,
    MAIN_WORK_POOL,
    MAIN_WORK_FLAG,
    MAIN_WORK_CLASS,
)
WHO_PUBLISHED = {
    "G": PUBLISHED["G"],
    "P": {
        GAPS["P"][0]: (-9.0, 4.5),
        "youngest_0_to_5": (None, None),
        "youngest_12_to_17": (None, None),
    },
    "Q": {
        GAPS["Q"][0]: (10.8, 5.4),
        "with_a_child": (None, None),
        "without_a_child": (None, None),
    },
    "T": {
        GAPS["T"][0]: (5.7, 2.9),
        "with_a_child": (None, None),
        "without_a_child": (None, None),
    },
    "H": {"18_to_59": (10.8, 2.5)},
    "I": PUBLISHED["I"],
    "J": PUBLISHED["J"],
}
#: Self-employed people in their main job, and the limit in people.
SELF_PUBLISHED, SELF_LIMIT = 740_800, 34_691.5
#: The two published counts between which the people with side income should be.
SIDE_RANGE = [147_200, 350_400]
#: The 20 fixed sets of random numbers for P20, and the largest mean distance.
SETS, P20_LIMIT = tuple(f":p{number:02d}" for number in range(1, 21)), 4.5
MAIN_WORK_SOURCE = (
    "Eurostat labour force survey, 2025: employers and own-account workers in their "
    "main job"
)
_HOME_TABLES = "Eurostat labour force survey, household tables, 2025"
_POINTS = "percent, with the distance and the limit in points"
_CELL = {
    "kind": AIM,
    "weights": "starting",
    "unit": "people",
    "passes_if": MARKS["A"]["passes_if"],
    "if_it_misses": "Stop: a fault in the code",
}
# After the P20 result, published evidence made P, P20 and R aims.
# Only the main run under the split rule reads the two new tests.
COUPLES_GAP = 100 * (87.4 / 144.2 - 309.7 / 379.4)
MEN_GAP = 84.3 - 93.2
FAMILY_LIMITS = {
    "R": (-18.5, 9.2),
    "couples_both_work": (COUPLES_GAP, abs(COUPLES_GAP) / 2),
    "men_large_families": (MEN_GAP, abs(MEN_GAP) / 2),
}


def _family_mark(name, if_it_misses):
    gap, limit = FAMILY_LIMITS[name]
    return {
        "kind": AIM if name == "R" else TEST,
        "weights": "calibrated",
        "unit": "verdict only",
        "passes_if": f"Within {limit:.3g} points of the published gap of {gap:.1f} points",
        "if_it_misses": if_it_misses,
    }


_CHANGE = (
    "After the P20 result, published evidence led us to make P, P20 and R aims. In "
    "builds with one rate for all mothers in a kind of home, P and P20 were tests."
)
WHO_MARKS = {
    "A": {
        **MARKS["A"],
        "kind": AIM,
        "label": "People with a job in each of the 72 cells, the first draw's winners "
        "included",
    },
    "A_first_draw": {
        **_CELL,
        "label": "Winners of the first job draw in each of its {count} cells",
        "source": "The cell's rate times its people: ONSS's rate for women of that "
        "region and age, times the group's job factor from Eurostat's household tables",
    },
    "A_main_work": {
        **_CELL,
        "label": "People whose main work is self-employment in each of the {count} cells",
        "source": f"The cell's rate times its people: {MAIN_WORK_SOURCE}",
    },
    "B": {
        **MARKS["B"],
        "kind": AIM,
        "if_it_misses": "A miss in a region holds a full-size run. Report the rest",
    },
    "C": {
        **MARKS["C"],
        "kind": AIM,
        "if_it_misses": "Withhold the result of that age",
    },
    "D": {
        **MARKS["D"],
        "kind": CHECK,
        "if_it_misses": "The classes need another look. No full-size run",
    },
    "D_self": {
        "kind": CHECK,
        "label": "The last resort of the main-work draw: people with neither US pay "
        "nor a US profit among people whose main work is self-employment",
        "weights": "starting and calibrated",
        "unit": "percent",
        "passes_if": "At most 2% overall and 10% in any cell, at both sets of weights",
        "if_it_misses": "Report. No claim about these people",
        "source": None,
    },
    "E": {
        "kind": CHECK,
        "label": "People with two of these: a Belgian job, main self-employment, one "
        "unemployment benefit, the other one, a Belgian pension. A pension may go "
        "with work",
        "weights": "none: surveyed rows",
        "unit": "rows",
        "passes_if": "Nobody",
        "if_it_misses": "Stop: a fault",
        "source": None,
    },
    "F": {**MARKS["F"], "kind": CHECK, "if_it_misses": "Stop: a fault"},
    "SELF": {
        "kind": AIM,
        "label": "People of 18 and over whose main work is self-employment",
        "weights": "calibrated",
        "unit": "people",
        "passes_if": f"Within {SELF_LIMIT:,} people",
        "if_it_misses": "Stop. Check the coverage and the rates",
        "source": f"{MAIN_WORK_SOURCE} (lfsa_egaps)",
    },
    "G": {
        **MARKS["G"],
        "kind": AIM,
        "label": "The share who work: women of 25 to 49 with a child under 18 at home, "
        "in homes with one adult less homes with two adults who name each other as "
        "partners. Households of 2024 and 2025",
        "if_it_misses": "Stop the next steps. No figures by family",
        "note": "The first job draw gives lone mothers and childless women their own "
        "rates, so this is an aim and isn't compared with chance.",
    },
    "P": {
        "kind": AIM,
        "note": _CHANGE,
        "label": "The share who work: women of 25 to 49 whose youngest child at home is "
        "under 6, less those whose youngest is 12 to 17",
        "weights": "calibrated",
        "unit": _POINTS,
        "passes_if": "The gap is within 4.5 points of Belgium's",
        "if_it_misses": "Stop. Limit claims about mothers",
        "source": _HOME_TABLES,
    },
    "P20": {
        "kind": AIM,
        "note": _CHANGE,
        "label": "P's distance, as the mean over 20 fixed sets of random numbers for "
        "all three draws",
        "weights": "calibrated by the build. Nothing is fitted again",
        "unit": "points",
        "passes_if": "At most 4.5 points",
        "if_it_misses": "As for P",
        "source": _HOME_TABLES,
    },
    "R": {
        **_family_mark("R", "Stop. Limit claims about large families"),
        "label": "Women of 25 to 49 who work, three or more children less two",
        "source": f"{_HOME_TABLES} (lfst_hheredch)",
        "note": _CHANGE,
    },
    "couples_both_work": {
        **_family_mark("couples_both_work", "No figure by number of earners in a home"),
        "label": "Couples in which both work, three or more children less two",
        "source": f"{_HOME_TABLES} (lfst_hhnhwhtc)",
        "note": "The rates reach the women's side only. Count each couple once in "
        "2024 and 2025. Exactly two adults must live in the home and name each "
        "other as partners. Eurostat counts homes with another adult separately "
        "as 'other type of household'.",
    },
    "men_large_families": {
        **_family_mark(
            "men_large_families", "No figure on fathers by number of children"
        ),
        "label": "Men of 25 to 49 who work, three or more children less two",
        "source": f"{_HOME_TABLES} (lfst_hheredch)",
    },
    "Q": {
        "kind": TEST,
        "label": "The share who work: men of 25 to 49 with a child under 18 at home, "
        "less those without",
        "weights": "calibrated",
        "unit": _POINTS,
        "passes_if": "The gap is within 5.4 points of Belgium's",
        "if_it_misses": "Stop",
        "source": _HOME_TABLES,
    },
    "T": {
        "kind": TEST,
        "label": "The share whose main work is self-employment: men of 25 to 49 with a "
        "child under 18 at home, less those without",
        "weights": "calibrated",
        "unit": _POINTS,
        "passes_if": "The gap is within 2.9 points of Belgium's",
        "if_it_misses": "No figures of self-employed men by family",
        "source": _HOME_TABLES,
    },
    "H": {
        "kind": CHECK,
        "label": "People of 18 to 59 in homes where nobody of any age works. Homes "
        "with only full-time students of 18 to 24 are left out",
        "weights": "calibrated",
        "unit": _POINTS,
        "passes_if": "Within 2.5 points",
        "if_it_misses": "No figure of these homes",
        "source": MARKS["H"]["source"],
    },
    "I": {
        **MARKS["I"],
        "kind": TEST,
        "if_it_misses": "Report it first. No pay, contribution or tax figures by sex. "
        "Try ranking pay within each sex on a third",
    },
    "J": {**MARKS["J"], "kind": TEST},
    "side_people": {
        "kind": CHECK,
        "label": "People with a Belgian job and a US profit or loss from "
        "self-employment. The rules don't see it",
        "weights": "calibrated",
        "unit": "people",
        "passes_if": "Between the two published counts",
        "if_it_misses": "Report",
        "source": "Eurostat lfsa_e2gps, 2025: employees with a self-employed second "
        "job. INASTI, end of 2025: people with a side activity",
        "note": "Only the verdict may leave an internal report. Counts from two "
        "versions of the job draw would give a small group.",
    },
}
_LINE = ("name", "published", "limit", "verdict")
_MARK = (
    *("kind", "label", "weights", "unit", "passes_if", "if_it_misses"),
    *("source", "note"),
)


def _public_mark(*fields):
    lines = {"verdict": None, "lines": {EACH: dict.fromkeys(fields)}}
    return {**dict.fromkeys(_MARK), "runs": {EACH: lines}}


_COMPARISON = {"label": None, "verdict": None, "marks": {EACH: {"verdict": None}}}
#: All that a public report holds while the build says who is self-employed. In the
#: marks on cells, the number wanted and the limit come from the model's people.
WHO_PUBLIC = {
    **dict.fromkeys(("notice", "state", "aimed_at", "limits_of_the_count")),
    "marks": {
        EACH: _public_mark(*_LINE),
        **dict.fromkeys(
            ("A", "A_first_draw", "A_main_work"), _public_mark("name", "verdict")
        ),
    },
    "against_chance": _COMPARISON,
    "against_random": _COMPARISON,
}
#: Who takes the place of the main workers in the two random controls.
EVERYBODY, ELIGIBLE = "everybody_without_a_job", "eligible_classes"
CHANCE_LABEL = (
    "The distance from the published gap, in points, of the rule and of two random "
    "choices of main workers. The first takes any adult without a job and decides: "
    "the rule's distance must be smaller. The second takes anybody in classes 1 to 4 "
    "and decides nothing. The cells, the rates, the jobs and the weights stay"
)
WHO_FIRST_CLASS = (
    "In {count} of 72 cells the winners of the first draw and the first US class fill "
    "the cell. There the other US answers decide nothing."
)
WHO_SAME_ORDER = (
    "Merging the first four classes gives the same I and J, to 0.1 point. So the "
    "order adds nothing we can measure there."
)
WHO_LIMITS = (
    "Whose main work is self-employment is a Belgian draw. It says nothing about what "
    "they earn, and the rules get no self-employment.",
    "The twenty sets repeat the three draws of work. A set in which the graph would "
    "refuse one of them doesn't count, and then P20 isn't measured. The unemployment "
    "draws aren't repeated.",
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
        verdict = "pass" if within(distance, limit) else "miss"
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


def _people(person, run, *, income=False):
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
            raise ValueError(f"In the {run} table, somebody has {what}.")
    region = pd.Index(REGIONS).get_indexer(person["region_nuts1"])
    sex = pd.Index(list(JOB_SEXES)).get_indexer(person["sex"])
    if (region < 0).any() or (sex < 0).any():
        raise ValueError(f"The {run} table holds an unknown region or sex.")
    age = numbers("age")
    components = PROFIT_CENTS if income else (NONFARM[1], FARM[1])
    nonfarm, farm = (numbers(column, signed=True) for column in components)
    side = job & ((nonfarm != 0) | (farm != 0))
    if income:
        if not np.array_equal(side, _true(person, SIDE_WORK_FLAG, run)):
            raise ValueError("Side work must follow the job and signed components.")
        earned = pay + numbers(GROSS_INCOME)
        works = job | _true(person, MAIN_WORK_FLAG, run)
    else:
        earned = pay + nonfarm + farm
        works = job | (nonfarm != 0) | (farm != 0)
    first_ages = [first for _, _, first, _, _ in JOB_AGES]
    band = np.searchsorted(first_ages, age, side="right") - 1
    code = numbers(JOB_CLASS)
    cell = (region * len(JOB_SEXES) + sex) * len(AGES) + band
    return SimpleNamespace(
        job=job,
        pay=pay,
        works=works,
        earned=earned,
        loss=(nonfarm < 0) | (farm < 0),
        side=side,
        code=code,
        last_resort=np.isin(code, LAST_RESORT),
        region=region,
        sex=sex,
        age=age,
        # Nobody under 15 is in a cell.
        in_cell=band >= 0,
        cell=cell,
        job_cell=np.where(band >= 0, cell, -1),
    )


def _true(person, name, run):
    column = person[name]
    if not pd.api.types.is_bool_dtype(column.dtype) or column.isna().any():
        raise ValueError(f"In the {run} table, {name} must be true or false.")
    return column.to_numpy(dtype=bool)


def _draw_inputs(people, person, household, home, run, *, before_build=False):
    """Read the pools and check both group columns before drawing anyone."""
    count, homes, age = len(person), len(household), people.age
    us_pay, nonfarm, farm = (_true(person, flag, run) for flag in JOB_FLAGS)
    student = _true(person, "enrolled_full_time", run)
    child = age < FIRST_ADULT_AGE
    children, adults = (
        np.bincount(home, group, minlength=homes)[home] for group in (child, ~child)
    )
    youngest = np.full(homes, np.inf)
    np.minimum.at(youngest, home, age)
    prime = (age >= WOMEN_FIRST_AGE) & (age <= WOMEN_LAST_AGE)
    female = people.sex == list(JOB_SEXES).index("female")
    group = np.where(
        prime & female,
        women_group_code(
            children == 0, adults == 1, youngest[home] < 6, children >= 3, np.where
        ),
        NO_GROUP,
    )
    columns = {WOMEN_GROUP: group}
    if first_group_column() == FIRST_GROUP:
        expected = np.zeros(count, dtype=int)
        for item in first_draw_groups():
            inside = (
                (group == item.code) & (age >= item.first[0]) & (age < item.first[-1])
            )
            expected[inside] = item.code
        columns[FIRST_GROUP] = expected
    if not before_build:
        if FIRST_GROUP in person and FIRST_GROUP not in columns:
            raise ValueError(f"The {run} table holds {FIRST_GROUP} from another rule.")
        for name, expected in columns.items():
            if name not in person or not np.array_equal(expected, person[name]):
                raise ValueError(
                    f"In the {run} table, {name} doesn't fit the ages, the sexes and the households."
                )
    people.__dict__.update(
        original=one_per_person(JOB_POOL, person[JOB_POOL], count).astype(int),
        # D reads US pay itself. The codes of the second draw are other codes.
        last_resort=~us_pay,
        last_self=~(us_pay | nonfarm | farm),
        us_pay=us_pay,
        us_profit=nonfarm | farm,
        employed=(person["labour_force_status"] == "employed").to_numpy(dtype=bool),
        student=student,
        group=group,
        prime=prime,
        female=female,
        children=children,
        adults=adults,
        youngest=youngest[home],
        ids=person["person_id"].to_numpy(),
        seeds=person["take_up_seed"].to_numpy(dtype=float),
    )
    if before_build:
        # A previous draw must never supply the groups for a new rule.
        person = person[["age", "sex", "region_nuts1"]].assign(**columns)
    people.first_cell = _draw_cells(person, first_job_assignment())
    people.main_cell = _draw_cells(person, main_work_assignment())


def _who_people(people, person, household, home, run, *, income=False):
    """Read the finished draws and partner records for the full report only."""
    if not generator.SPLIT_MOTHERS:
        check_first_draw_jobs(person)
    _draw_inputs(people, person, household, home, run)
    count, homes, age = len(person), len(household), people.age
    adults, student = people.adults, people.student
    child = age < FIRST_ADULT_AGE
    main, first = (
        _true(person, name, run) for name in (MAIN_WORK_FLAG, FIRST_JOB_FLAG)
    )
    if (main & child).any():
        raise ValueError(f"In the {run} table, somebody under 18 has main work.")
    ids = pd.Index(person["person_id"])
    partner = person["partner_person_id"].astype("Int64").fillna(-1).astype("int64")
    mate = ids.get_indexer(partner)
    couple = (
        (mate >= 0)
        & (mate[mate] == np.arange(count))
        & (mate != np.arange(count))
        & (home[mate] == home)
        & (adults == 2)
        & ~child
        & ~child[mate]
    )
    years = [int(json.loads(text)[0][1]) for text in household["source_household_id"]]
    only_students = (
        np.bincount(home, ~(student & (age >= 18) & (age <= 24)), minlength=homes) == 0
    )
    people.__dict__.update(
        main=main,
        first=first,
        works=people.job | main,
        earned=people.earned if income else people.pay,
        couple=couple,
        mate=mate,
        recent=np.isin(years, MOTHER_YEARS)[home],
        only_students=only_students[home],
    )
    people.job_code = _second_order(people, first)
    people.main_code = _main_order(people, people.job)
    people.overlaps = _overlaps(person, people, run)
    return people


def _overlaps(person, people, run):
    """Who has two things that exclude each other. None: nobody measured it."""
    flags = {
        name: _true(person, name, run)
        for name in (JOBSEEKER_FLAG, OTHER_FLAG, UNEMPLOYMENT_FLAG, RECEIVES_PENSION)
        if name in person
    }
    pension = flags.pop(RECEIVES_PENSION, None)
    paid = np.logical_or.reduce(list(flags.values())) if flags else None

    def both(one, other):
        return None if one is None or other is None else one & other

    found = {
        "a Belgian job and main self-employment": people.job & people.main,
        "a Belgian job and an unemployment benefit": both(people.job, paid),
        "main self-employment and an unemployment benefit": both(people.main, paid),
        "both unemployment benefits": both(
            flags.get(JOBSEEKER_FLAG), flags.get(OTHER_FLAG)
        ),
    }
    if pension is not None:
        found["a pension and an unemployment benefit"] = both(pension, paid)
    return found


def _second_order(people, first):
    """The second job draw's classes, after ``first`` won the first draw."""
    drawn_before = people.first_cell >= 0
    return np.select([first, drawn_before], [1, JOB_ORDER_BARRED], people.original + 1)


def _main_order(people, job):
    """The classes of the main-work draw, once ``job`` says who has a Belgian job."""
    return np.select(
        [
            job | (people.age < FIRST_ADULT_AGE),
            people.us_profit,
            people.us_pay & people.employed & ~people.student,
            people.us_pay,
            np.isin(people.original, LAST_RESORT),
        ],
        [MAIN_WORK_BARRED, 1, 2, 3, 4],
        MAIN_WORK_BARRED,
    )


def _draw_cells(person, assignment):
    """Use the kernel's predicates once per distinct set of answers.

    A mask per cell on the full table would keep many copies of the same
    answer in memory. The predicates only read the declared domains.
    """
    keys = pd.MultiIndex.from_frame(person[list(assignment["input_domains"])])
    distinct = keys.unique()
    _, masks = _cell_masks(distinct.to_frame(index=False), assignment)
    found = np.full(len(distinct), -1, dtype=int)
    for place, mask in enumerate(masks):
        found[mask] = place
    return found[distinct.get_indexer(keys)]


def _cell_rates(cells, rates):
    """The rate of each declared cell, as the draw's own kernel works it out."""
    found = []
    for cell in cells:
        names = *cell["numerator"], *cell["denominator"]
        if missing := [name for name in names if name not in rates]:
            raise ValueError(f"The rates lack {missing}.")
        above, below = (
            math.fsum(float(rates[name]) for name in cell[side]) / len(cell[side])
            for side in ("numerator", "denominator")
        )
        if not 0 <= above <= below or not below > 0:
            raise ValueError(f"The cell {cell['name']} has no rate from 0 to 1.")
        found.append(above / below)
    return np.array(found)


def _declared(rates):
    """The names and rates of the three draws' cells."""
    first = women_job_cells()
    expected = {
        name for cell in first for name in (*cell["numerator"], *cell["denominator"])
    }
    if any(
        name.partition("__")[0] in (WOMEN_EMPLOYEES_CONTRACT, WOMEN_RESIDENTS_CONTRACT)
        and name not in expected
        for name in rates
    ):
        raise ValueError("The rates include a first-draw row from another rule.")
    return {
        draw: SimpleNamespace(
            names=[cell["name"] for cell in cells], rates=_cell_rates(cells, rates)
        )
        for draw, cells in (
            ("first", first),
            ("jobs", job_cells()),
            ("main", main_work_cells()),
        )
    }


def _numbers(people, stream):
    """Everybody in the order of one stream's random numbers, as the kernel has it."""
    draws = derive_take_up_draws(people.seeds, receipt_draw_key(stream, "0"))
    return keyed_tie_order(draws, people.ids, seed=0, salt=stream)


def _fill(cell, declared, weights, order, code, barred, by_class=True):
    """Who is chosen, and the names of the cells that run out of people.

    Without ``by_class`` everybody who isn't barred has the same chance.
    """
    if by_class:
        order = order[np.argsort(code[order], kind="stable")]
    order = order[cell[order] >= 0]
    order = order[np.argsort(cell[order], kind="stable")]
    ends = np.searchsorted(cell[order], np.arange(len(declared.rates) + 1))
    chosen, short = np.zeros(len(cell), dtype=bool), []
    for place, rate in enumerate(declared.rates):
        members = order[ends[place] : ends[place + 1]]
        whole = math.fsum(weights[members].tolist())
        wanted = float(rate) * whole
        free = members[code[members] != barred]
        available = math.fsum(weights[free].tolist())
        if wanted - available > RECEIPT_RELATIVE_TOLERANCE * whole:
            short.append(declared.names[place])
        chosen[free[: _nearest_run(weights[free], wanted)]] = True
    return chosen, short


def _job_shortages(cell, declared, weights, first, order):
    """Would the second draw stop short of the last winner in its own order?

    Winners come first. An excess within rounding tolerance fits, and a larger
    excess can still fit if the nearest whole run includes the last winner.
    """
    winners = order[first[order]]
    cells = cell[winners]
    for place in np.unique(cells):
        if place < 0:
            raise ValueError("A first-draw winner is outside the job cells.")
        whole = math.fsum(weights[cell == place].tolist())
        wanted = float(declared.rates[place]) * whole
        held = weights[winners[cells == place]]
        excess = math.fsum(held.tolist()) - wanted
        if excess <= RECEIPT_RELATIVE_TOLERANCE * whole:
            continue
        if _nearest_run(held, wanted) < len(held):
            yield f"jobs, {declared.names[place]}: shortage of jobs for first-draw winners"


def _draw_all(people, declared, weights, tag=""):
    """The three draws, and the two random controls of the last one.

    ``tag`` ends the name of each stream. Without it these are the build's streams.
    Both controls use the main-work stream and keep the same people with a job.

    ``refused`` says why the graph would stop. After a refusal of the job draws there
    is no third draw, as in the graph.
    """
    found = SimpleNamespace(refused=[])

    def fill(draw, cell, order, code, barred, by_class=True):
        chosen, short = _fill(
            cell, declared[draw], weights, order, code, barred, by_class
        )
        found.refused += [f"{draw}, {name}: too few people" for name in short]
        return chosen

    order = _numbers(people, FIRST_JOB_STREAM + tag)
    found.first = fill("first", people.first_cell, order, people.original, JOB_BARRED)
    order = _numbers(people, JOB_STREAM + tag)
    if generator.SPLIT_MOTHERS:
        found.refused.extend(
            _job_shortages(
                people.job_cell, declared["jobs"], weights, found.first, order
            )
        )
        if found.refused:
            return found
    found.job_code = _second_order(people, found.first)
    found.job = fill("jobs", people.job_cell, order, found.job_code, JOB_ORDER_BARRED)
    lost = found.first & ~found.job
    if lost.any():
        if generator.SPLIT_MOTHERS:
            for place in np.unique(people.job_cell[lost]):
                name = declared["jobs"].names[place]
                found.refused.append(
                    f"jobs, {name}: fault, a first-draw winner has no job"
                )
        else:
            found.refused.append("jobs: a winner of the first draw has no job")
    if found.refused:
        return found
    order = _numbers(people, MAIN_WORK_STREAM + tag)
    found.main_code = _main_order(people, found.job)
    main = "main", people.main_cell, order
    found.rule = fill(*main, found.main_code, MAIN_WORK_BARRED)
    anybody = np.where(found.job | (people.age < FIRST_ADULT_AGE), MAIN_WORK_BARRED, 1)
    found.controls = {
        EVERYBODY: fill(*main, anybody, MAIN_WORK_BARRED, False),
        ELIGIBLE: fill(*main, found.main_code, MAIN_WORK_BARRED, False),
    }
    return found


def _work_class(person, run):
    """What be.jobs.pool of this run makes of the answers in a finished table."""
    operations = {
        "eq": np.equal,
        "gt": np.greater,
        "ge": np.greater_equal,
        "le": np.less_equal,
        "where": np.where,
        "and": lambda *values: np.logical_and.reduce(np.broadcast_arrays(*values)),
        "or": lambda *values: np.logical_or.reduce(np.broadcast_arrays(*values)),
    }

    def value(expression):
        if not isinstance(expression, list):
            return expression
        name, *given = expression
        if name == "column":
            return person[given[0]].to_numpy()
        return operations[name](*map(value, given))

    return value(job_pool_expression(run))


def _check_work_class(person, run):
    """Each run's classes must be the ones that its own rule gives these answers.

    So a table under another run's name is refused, the main one included.
    """
    if missing := [name for name in POOL_COLUMNS if name not in person]:
        raise ValueError(
            f"The {run} table has no {missing}, so nobody can check its work classes."
        )
    if person[list(POOL_COLUMNS)].isna().any(axis=None):
        raise ValueError(f"In the {run} table, somebody's answers have a gap.")
    # The kernel refuses the same. A flag of 2 would count as yes here and as no later.
    for name in ("enrolled_full_time", *JOB_FLAGS):
        _true(person, name, run)
    for name in ("age", "usual_weekly_hours", "weeks_looking_for_work"):
        if not np.isfinite(person[name].to_numpy(dtype=float)).all():
            raise ValueError(f"In the {run} table, {name} must be finite.")
    if not np.array_equal(person[JOB_POOL].to_numpy(), _work_class(person, run)):
        raise ValueError(
            f"The {run} table has another {JOB_POOL} than that run gives these answers. "
            "Is it another run's?"
        )


def _check_control_inputs(tables):
    """A control changes who works. What people brought along is the main run's."""
    main = tables["main"]
    for run in JOB_RUNS:
        for name in DONOR_COLUMNS:
            held = [name in table for table in (main, tables[run])]
            if not any(held):
                continue
            if not all(held) or not np.array_equal(
                *(
                    table[name].to_numpy(dtype=object, na_value=None)
                    for table in (main, tables[run])
                )
            ):
                raise ValueError(
                    f"The {run} table has another {name} than the main run's."
                )


def _check_only_draw(person, people, rates, weights, run, receipt):
    """Repeat the job draw of a build without the self-employment step.

    Only the main run has a ``receipt``. It must fit the draw too.
    """
    if "take_up_seed" not in person:
        raise ValueError(
            f"The {run} table has no take_up_seed, so nobody can repeat its draw."
        )
    declared = SimpleNamespace(names=CELLS, rates=rates.ravel())
    numbers = SimpleNamespace(
        ids=person["person_id"].to_numpy(),
        seeds=person["take_up_seed"].to_numpy(dtype=float),
    )
    # The draw reads the pool's class. The class that it writes is only a copy.
    code = one_per_person(JOB_POOL, person[JOB_POOL], len(person)).astype(int)
    chosen, short = _fill(
        people.job_cell,
        declared,
        weights,
        _numbers(numbers, JOB_STREAM),
        code,
        JOB_BARRED,
    )
    if short:
        raise ValueError(f"The graph would refuse the {run} run's own draw: {short}.")
    for name, values in {
        JOB_FLAG: chosen,
        JOB_CLASS: np.where(people.in_cell, code, 0),
    }.items():
        if not np.array_equal(person[name].to_numpy(), values):
            raise ValueError(
                f"Repeating the draw gives another {name} than the {run} run's. Either "
                "the tables, rates and weights are of different builds, or this is a "
                "fault: stop."
            )
    if receipt is not None:
        _check_draw_receipt(
            "the job draw",
            receipt,
            declared,
            JOB_STREAM,
            weights,
            (people.job_cell, code, chosen),
            list(range(1, JOB_BARRED)),
        )


def _check_draws(person, people, drawn, run="main"):
    """A run's own streams must give that run's own people, one by one."""
    if drawn.refused:
        raise ValueError(
            f"The graph would refuse the {run} run's own draws: {drawn.refused}."
        )
    counted = people.age >= JOB_FIRST_AGE
    grouped = people.first_cell >= 0
    for name, values in {
        FIRST_JOB_FLAG: drawn.first,
        FIRST_JOB_CLASS: np.where(grouped, people.original, 0),
        JOB_ORDER: drawn.job_code,
        JOB_CLASS: np.where(counted, drawn.job_code, 0),
        JOB_FLAG: drawn.job,
        MAIN_WORK_POOL: drawn.main_code,
        MAIN_WORK_CLASS: np.where(counted, drawn.main_code, 0),
        MAIN_WORK_FLAG: drawn.rule,
    }.items():
        if not np.array_equal(person[name].to_numpy(), values):
            raise ValueError(
                f"Repeating the draws gives another {name} than the {run} run's. Either "
                "the tables, rates and weights are of different builds, or this is a "
                "fault: stop."
            )


def _check_draw_receipt(label, receipt, declared, stream, weights, draw, classes):
    """Refuse a receipt that doesn't fit one draw's order, rates and winners.

    ``draw`` is each person's cell, class and whether they won.
    """
    cell, code, chosen = draw
    if receipt is None:
        raise ValueError(f"The receipt of {label} is missing.")
    rows = receipt["cells"]
    if [row["cell"] for row in rows] != declared.names:
        raise ValueError(
            f"The receipt of {label} must hold its {len(declared.names)} cells, in "
            "order."
        )
    if (receipt.get("stream"), receipt["mode"]) != (stream, "ordered"):
        raise ValueError(f"The receipt of {label} is of another stream or mode.")

    def by_cell(mask):
        held = mask & (cell >= 0)
        return np.bincount(cell[held], weights[held], minlength=len(rows))

    columns = {
        "rate": declared.rates,
        "wanted": declared.rates * by_cell(cell >= 0),
        "got": by_cell(chosen),
    }
    pairs = [(name, [row[name] for row in rows], columns[name]) for name in columns]
    if any([item["class"] for item in row["classes"]] != classes for row in rows):
        raise ValueError(f"The receipt of {label} must hold the classes {classes}.")
    for place, number in enumerate(classes):
        for name, mask in (("available", code == number), ("taken", chosen)):
            pairs.append(
                (
                    f"{name} of class {number}",
                    [row["classes"][place][name] for row in rows],
                    by_cell(mask & (code == number)),
                )
            )
    for name, stated, values in pairs:
        if not np.allclose(stated, values, rtol=1e-6, atol=1e-6):
            raise ValueError(
                f"The receipt of {label}: its {name} doesn't fit the rates and the "
                "main table at starting weights. Is it from another run?"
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
    age = people.age
    mother = _mothers(person, household, home, people)
    partnered = person["partner_person_id"].notna().to_numpy()
    idle = np.bincount(home, people.works, minlength=len(household)) == 0
    return {
        "G": {
            "lone": (people.works, mother & ~partnered),
            "partnered": (people.works, mother & partnered),
        },
        "H": {"18_to_59": (idle[home], (age >= 18) & (age <= 59))},
        **_pay_groups(people, high_pay),
    }


def _pay_groups(people, high_pay):
    """The same for I and J."""
    job, age, high = people.job, people.age, people.pay >= high_pay
    return {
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


def _family_verdict(mark, people, weights):
    """Return only a verdict. Never put either group's figures into a report."""
    counted = people.works
    if mark == "couples_both_work":
        # One row per home. Both partners have the household's weight.
        among = people.couple & people.recent & (people.ids < people.ids[people.mate])
        counted = counted & counted[people.mate]
    else:
        among = people.prime & (people.female if mark == "R" else ~people.female)
    large = _share(counted, among & (people.children >= 3), weights)
    two = _share(counted, among & (people.children == 2), weights)
    if large is None or two is None:
        return NOT_MEASURED
    target, limit = FAMILY_LIMITS[mark]
    return "pass" if within(abs(large - two - target), limit) else "miss"


def _p_groups(people):
    mother = people.prime & people.female & (people.children > 0)
    teenager = (people.youngest >= 12) & (people.youngest <= 17)
    return mother & (people.youngest <= 5), mother & teenager


def _who_groups(people, home, high_pay):
    """The same while the build says who is self-employed, with P, Q and T."""
    works, prime = people.works, people.prime
    mother = prime & people.female & (people.children > 0)
    father = prime & ~people.female & (people.children > 0)
    childless = prime & ~people.female & (people.children == 0)
    linked = mother & people.recent
    young, older = _p_groups(people)
    grown = (people.age >= 18) & (people.age <= 59)
    idle = np.bincount(home, works)[home] == 0
    return {
        "G": {
            "lone": (works, linked & (people.adults == 1)),
            "partnered": (works, linked & people.couple),
        },
        "P": {
            "youngest_0_to_5": (works, young),
            "youngest_12_to_17": (works, older),
        },
        "Q": {"with_a_child": (works, father), "without_a_child": (works, childless)},
        "T": {
            "with_a_child": (people.main, father),
            "without_a_child": (people.main, childless),
        },
        "H": {"18_to_59": (idle, grown & ~people.only_students)},
        **_pay_groups(people, high_pay),
    }


def _shares(groups, weights):
    """The model's percentages for G to J, by the names in ``PUBLISHED``."""
    shares = {
        mark: {name: _share(*pair, weights) for name, pair in pairs.items()}
        for mark, pairs in groups.items()
    }
    for mark in shares.keys() & GAPS.keys():
        name, one, other = GAPS[mark]
        parts = shares[mark][one], shares[mark][other]
        gap = None if None in parts else parts[0] - parts[1]
        shares[mark] = {name: gap, **shares[mark]}
    return shares


def _share_lines(published, shares):
    return [
        _line(
            name,
            shares[name],
            figure,
            None if None in (shares[name], figure) else abs(shares[name] - figure),
            limit,
        )
        for name, (figure, limit) in published.items()
    ]


def _by_cell(people, values):
    """The sum of ``values`` in each of the 72 cells."""
    inside = people.in_cell
    return np.bincount(people.cell[inside], values[inside], minlength=len(CELLS))


def _in_cells(cell, values, count):
    """The sum of ``values`` in each of ``count`` cells. -1 is no cell."""
    inside = cell >= 0
    return np.bincount(cell[inside], values[inside], minlength=count)


def _mark_a(cell, chosen, names, rates, weights):
    """Each cell of a draw: who is chosen, beside its rate times everybody.

    A cell that holds nobody has a line without figures, which nobody measured.
    """
    inside, count = cell >= 0, len(names)
    heaviest = np.zeros(count)
    np.maximum.at(heaviest, cell[inside], weights[inside])
    found = _in_cells(cell, weights * chosen, count)
    wanted = rates * _in_cells(cell, weights, count)
    rows = zip(names, found, wanted, heaviest, strict=True)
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


def _mark_d(last_resort, chosen, cell, names, weights_by_name, who):
    """The last resort among the people chosen, overall and in the worst cell.

    With ``who``, a cell in which nobody was chosen has no share. Then the other cells
    can give a miss, but no pass.
    """
    lines = []
    for name, weights in weights_by_name.items():
        overall = _share(last_resort, chosen, weights)
        lines.append(_line(f"overall, {name} weights", overall, None, overall, 2))
        whole = _in_cells(cell, weights * chosen, len(names))
        last = _in_cells(cell, weights * (chosen & last_resort), len(names))
        shares = 100 * np.divide(last, whole, out=np.zeros(len(names)), where=whole > 0)
        worst = int(shares.argmax())
        share = float(shares[worst])
        line = _line(
            f"highest cell, {names[worst]}, {name} weights", share, None, share, 10
        )
        if who:
            # The worst cell says something of the model, so it isn't in the name.
            line |= {"name": f"highest cell, {name} weights", "cell": names[worst]}
            if line["verdict"] == "pass" and not (whole > 0).all():
                line["verdict"] = NOT_MEASURED
        lines.append(line)
    return lines


def _who_lines(people, weights, declared, run):
    """The lines of the marks that only the state ``who`` has, but not P20's."""
    calibrated = weights["calibrated"]
    first, main = declared["first"], declared["main"]
    working = float(calibrated[people.main].sum())
    side = float(calibrated[people.side].sum())
    low, high = SIDE_RANGE
    # On an edge of the range, rounding gives no distance.
    inside = within(low, side) and within(side, high)
    outside = 0.0 if inside else max(low - side, side - high)
    draw = people.main, people.main_cell, main.names
    return {
        "A_first_draw": _mark_a(
            people.first_cell,
            people.first,
            first.names,
            first.rates,
            weights["starting"],
        ),
        "A_main_work": _mark_a(
            people.main_cell, people.main, main.names, main.rates, weights["starting"]
        ),
        "D_self": []
        if run == RANDOM
        else _mark_d(people.last_self, *draw, weights, who=True),
        "E": [
            _line(name, None, 0, None, 0)
            if group is None
            else _line(name, int(group.sum()), 0, int(group.sum()), 0)
            for name, group in people.overlaps.items()
        ],
        "SELF": [
            _line(
                "18_and_over",
                working,
                SELF_PUBLISHED,
                abs(working - SELF_PUBLISHED),
                SELF_LIMIT,
            )
        ],
        # Only the main run has it, from ``_chance``.
        "P20": [],
        "side_people": [_line("all_ages", side, SIDE_RANGE, outside, 0)],
    }


def _marks(people, groups, weights, counts, run, declared=None):
    """Every mark of one run: its lines and one verdict.

    ``declared`` holds the cells of the three draws, while the build says who is
    self-employed.
    """
    employees, residents = counts
    calibrated = weights["calibrated"]
    before, after = (
        _shares(groups, values) for values in (weights["starting"], calibrated)
    )
    rates = (employees / residents).ravel()
    draw = people.job, people.job_cell, CELLS
    lines = {
        "A": _mark_a(people.job_cell, people.job, CELLS, rates, weights["starting"]),
        "B": _mark_b(people, calibrated, employees),
        "C": _mark_c(people, calibrated, employees),
        # Everybody who may have a job has code 1 in this run.
        "D": []
        if run == RANDOM
        else _mark_d(people.last_resort, *draw, weights, who=declared is not None),
        "E": [],
        "F": [],
        **{
            name: _share_lines(rows, after[name])
            for name, rows in (PUBLISHED if declared is None else WHO_PUBLISHED).items()
        },
    }
    if declared is not None:
        lines |= _who_lines(people, weights, declared, run)
        lines = {name: lines[name] for name in WHO_MARKS if name not in FAMILY_LIMITS}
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


def _named(marks):
    """ "G, I and J", or "I and J"."""
    *most, last = marks
    return f"{', '.join(most)} and {last}"


def _against_random(runs, compared=COMPARED):
    """Whether the rule is closer than chance on G, I and J. Equal is a miss."""

    def farthest(run, mark):
        found = [line["distance"] for line in _limited(runs[run], mark)]
        return None if None in found else max(found)

    lines = {}
    for mark in compared:
        main, chance = farthest("main", mark), farthest(RANDOM, mark)
        if None in (main, chance):
            verdict = NOT_MEASURED
        else:
            verdict = "miss" if within(chance, main) else "pass"
        lines[mark] = {"main": main, RANDOM: chance, "verdict": verdict}
    return {
        "label": "The largest distance from the published figures, in points. The main "
        f"run's must be smaller than the {RANDOM} run's on {_named(compared)}",
        "verdict": _verdict(lines.values()),
        "marks": lines,
    }


def _order(runs, compared=COMPARED, same=SAME_ORDER):
    """How far the merged classes move G, I and J, and what it means if they don't."""
    gaps = [
        None
        if None in (one["model"], other["model"])
        else one["model"] - other["model"]
        for mark in compared
        for one, other in zip(
            runs["main"][mark]["lines"], runs[MERGED][mark]["lines"], strict=True
        )
        if one["limit"] is not None
    ]
    largest = None if None in gaps else max(map(abs, gaps))
    return {
        "label": f"The largest difference between the main run and {MERGED} on "
        f"{_named(compared)}, in points",
        "largest_difference": largest,
        "note": same if largest is not None and within(largest, 0.1) else None,
    }


def _distance(mark, job, main, among, weights):
    """P's, Q's or T's distance from the published gap, or None.

    ``among`` are the two groups that the gap compares.
    """
    counted = main if mark == "T" else job | main
    one, other = (_share(counted, group, weights) for group in among)
    if None in (one, other):
        return None
    return abs(one - other - WHO_PUBLISHED[mark][GAPS[mark][0]][0])


def mothers_aims(person, household, *, starting, calibrated, rates):
    """Check the preselected table with US flags and job classes, before a build.

    Only P, P20 and R may be read here. A shortage names the cell alone.
    Stop on a miss or an unmeasured aim. Never try another rule on this table.
    """
    if not generator.SPLIT_MOTHERS:
        raise ValueError("Mothers' aims require the split rule.")
    count = len(person)
    starting = one_per_person("The starting weights", starting, count)
    calibrated = one_per_person("The calibrated weights", calibrated, count)
    if not (starting > 0).all():
        # The kernel can leave a winner of weight zero without a job.
        raise ValueError("Every starting weight must be above zero.")
    people = SimpleNamespace(
        age=one_per_person("age", person["age"], count),
        sex=pd.Index(list(JOB_SEXES)).get_indexer(person["sex"]),
        job_cell=_draw_cells(person, job_assignment()),
    )
    _draw_inputs(
        people, person, household, _homes(person, household), "main", before_build=True
    )
    declared = _declared(rates)
    groups = _p_groups(people)

    def distance(tag):
        found = _draw_all(people, declared, starting, tag)
        if found.refused:
            raise ValueError(", ".join(found.refused))
        if not tag:
            people.works = found.job | found.rule
        return _distance("P", found.job, found.rule, groups, calibrated)

    def verdict(value, limit):
        if value is None:
            return NOT_MEASURED
        return "pass" if within(value, limit) else "miss"

    p = distance("")
    distances = [distance(tag) for tag in SETS]
    mean = None if None in distances else math.fsum(distances) / len(SETS)
    result = {
        "P": verdict(p, WHO_PUBLISHED["P"][GAPS["P"][0]][1]),
        "P20": verdict(mean, P20_LIMIT),
        "R": _family_verdict("R", people, calibrated),
    }
    if set(result.values()) != {"pass"}:
        raise ValueError(f"Stop before the build. Mothers' aims {result}.")
    return result


def _chance(people, groups, declared, weights, drawn):
    """The rule beside two random choices, on the build's streams and on 20 others.

    Returns that block and P20's lines. ``drawn`` are the draws on the build's streams.
    Nothing is fitted again. All 20 sets have to count, or no mean is measured.
    """
    calibrated = weights["calibrated"]
    among = {mark: [groups[mark][name][1] for name in GAPS[mark][1:]] for mark in "PQT"}

    def measure(found):
        """For each mark, the distance of the rule and of both controls."""
        chosen = {"rule": found.rule, **found.controls}
        return {
            mark: {
                name: _distance(mark, found.job, main, pair, calibrated)
                for name, main in chosen.items()
            }
            for mark, pair in among.items()
        }

    def closer(rule, chance):
        return not within(chance, rule)

    marks = {}
    for mark, distances in measure(drawn).items():
        if None in distances.values():
            verdict = NOT_MEASURED
        else:
            better = closer(distances["rule"], distances[EVERYBODY])
            verdict = "pass" if better else "miss"
        marks[mark] = {**distances, "verdict": verdict}

    sets, refused = [], {}
    for tag in SETS:
        found = _draw_all(people, declared, weights["starting"], tag)
        if found.refused:
            refused[tag] = found.refused
        else:
            sets.append(measure(found))
    twenty = {}
    for mark in among:
        names = ("rule", EVERYBODY, ELIGIBLE)
        rows = {name: [row[mark][name] for row in sets] for name in names}
        if refused or any(None in values for values in rows.values()):
            twenty[mark] = dict.fromkeys(names, NOT_MEASURED)
            continue
        limit = WHO_PUBLISHED[mark][GAPS[mark][0]][1]
        twenty[mark] = {
            **{name: math.fsum(values) / len(SETS) for name, values in rows.items()},
            "sets_that_pass": sum(within(value, limit) for value in rows["rule"]),
            **{
                f"sets_closer_than_{name}": sum(
                    closer(rule, chance)
                    for rule, chance in zip(rows["rule"], rows[name], strict=True)
                )
                for name in (EVERYBODY, ELIGIBLE)
            },
        }
    mean = twenty["P"]["rule"]
    mean = None if mean == NOT_MEASURED else mean
    block = {
        "label": CHANCE_LABEL,
        "verdict": _verdict(marks.values()),
        "marks": marks,
        "twenty_sets": {
            "label": "The same as a mean over the 20 fixed sets, with how many sets "
            "pass and in how many the rule is closer. If the graph would refuse a set, "
            "nothing here is measured",
            "sets_that_the_graph_refuses": refused,
            "marks": twenty,
        },
    }
    return block, [_line("mean_distance", mean, None, mean, P20_LIMIT)]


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


def _who_members(people):
    """The same while the build says who is self-employed. No contribution is one."""
    lost = people.us_pay & ~people.job
    return {
        "lost": lost,
        "lost_with_main_work": lost & people.main,
        "loss": people.loss & ~people.us_pay & (people.original != JOB_BARRED),
    }


def _pay_of_jobs(people, weights):
    """Pay by region and in total. Nothing fits it."""

    def total(mask, values=1.0):
        return float((weights * values)[mask].sum())

    by_region = {
        name: people.job & (people.region == place)
        for place, name in enumerate(REGIONS)
    }
    return {
        "label": "compared, never fitted",
        "mean_by_region": {
            name: total(mask, people.pay) / total(mask) if total(mask) else None
            for name, mask in by_region.items()
        },
        "total": total(people.job, people.pay),
    }


def _who_group_figures(people, members, weights):
    """People whom the draws move in ways that no mark shows, and their pay."""
    held = {name: float(weights[mask].sum()) for name, mask in members.items()}
    return {
        "us_pay_without_a_belgian_job": {
            "label": "People with US pay and no Belgian job",
            "people": held["lost"],
            "with_main_work": held["lost_with_main_work"],
            "note": "The second figure is those whose main work is self-employment.",
        },
        "loss_and_not_barred": {
            "label": "People with a loss from US self-employment and no US pay who "
            "weren't barred from a job. A loss is no work here",
            "people": held["loss"],
        },
        "pay": _pay_of_jobs(people, weights),
    }


def _groups(person, people, members, weights):
    """People whom the step moves in ways that no mark shows, and their pay."""

    def total(mask, values=1.0):
        return float((weights * values)[mask].sum())

    contributions = one_per_person(SELF_EMPLOYED, person[SELF_EMPLOYED], len(person))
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
        "pay": _pay_of_jobs(people, weights),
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


def who_columns():
    """Additional person columns for a jobs report in the state ``who``."""
    return (*WHO_COLUMNS, FIRST_GROUP) if generator.SPLIT_MOTHERS else WHO_COLUMNS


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
    state,
    internal=False,
    first_receipt=None,
    main_work_receipt=None,
):
    """One dictionary: marks, counts and labels. Writes nothing.

    ``person`` and ``household`` are the tables on be.family_benefits. ``starting``
    and ``calibrated`` are each person's weight before and after calibration, in the
    table's order. ``rates`` holds the name and value of each of the 360 rows, and
    ``receipt`` is be.jobs.choose's. ``controls`` holds the same person columns from
    each control run, by its name, or is None. The report uses the main run's
    weights for both controls. Their own weights match while the unemployment
    step is off and can differ when it is on.
    Every table must hold ``take_up_seed`` and ``POOL_COLUMNS``: the report works out
    each run's classes again and repeats its draws.
    Figures for small groups are withheld, unless the report is ``internal``.

    ``state`` says whether the build says who is self-employed: ``who``, ``income`` or ``off``. With
    ``who`` the person tables also hold ``who_columns()``, and ``rates`` the rows of
    the two other draws. Their receipts are ``first_receipt`` (be.jobs.choose_women's)
    and ``main_work_receipt`` (be.self.choose's). The report then holds no figure from
    the model, unless it is ``internal``.
    """
    count = len(person)
    needed = who_columns()
    who = self_employment_step(person, state, needed, "main")
    if not who and (first_receipt is not None or main_work_receipt is not None):
        raise ValueError(
            "The build doesn't say who is self-employed, so it has one job draw. Leave "
            "the two other receipts out."
        )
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
        self_employment_step(table, state, needed, run)
        if not np.array_equal(table["person_id"], person["person_id"]):
            raise ValueError(f"The {run} table holds other people or another order.")
    if not person["person_id"].is_unique:
        raise ValueError("The person table holds somebody twice.")
    counts = tuple(_published_counts(rates))
    people = {
        run: _people(table, run, income=state == SELF_INCOME)
        for run, table in tables.items()
    }
    if who:
        home = _homes(person, household)
        for run, table in tables.items():
            _who_people(
                people[run], table, household, home, run, income=state == SELF_INCOME
            )
    # What each run's pool wrote. The second job draw has other codes.
    codes = {run: one.original if who else one.code for run, one in people.items()}
    for run in people.keys() - {"main"}:
        if np.isin(codes[run], MERGED_CODES).any():
            raise ValueError(
                f"The {run} table has codes 2 to 4, which that run never gives. Is it "
                "the main run's?"
            )
    if controls is not None and np.isin(codes[RANDOM], LAST_RESORT).any():
        raise ValueError(
            f"The {RANDOM} table has codes 5 to 8, which that run never gives. Are the "
            "two controls swapped?"
        )
    if controls is not None:
        _check_control_inputs(tables)
    for run, table in tables.items():
        _check_work_class(table, run)
    high_pay = float(HIGH_DAILY_PAY * Fraction(str(annual_factor)))
    if who:
        declared = _declared(rates)
        if generator.SPLIT_MOTHERS:
            # Controls have no receipt. Use their own winners and the same job rates.
            for run, one in people.items():
                short = list(
                    _job_shortages(
                        one.job_cell,
                        declared["jobs"],
                        weights["starting"],
                        one.first,
                        _numbers(one, JOB_STREAM),
                    )
                )
                if short:
                    raise ValueError(", ".join(short))
                check_first_draw_jobs(tables[run], receipt if run == "main" else None)
        main = people["main"]
        for label, one, draw, stream, taken, last in (
            (
                "the first job draw",
                first_receipt,
                "first",
                FIRST_JOB_STREAM,
                (main.first_cell, main.original, main.first),
                JOB_BARRED,
            ),
            (
                "the job draw",
                receipt,
                "jobs",
                JOB_STREAM,
                (main.job_cell, main.job_code, main.job),
                JOB_ORDER_BARRED,
            ),
            (
                "the main-work draw",
                main_work_receipt,
                "main",
                MAIN_WORK_STREAM,
                (main.main_cell, main.main_code, main.main),
                MAIN_WORK_BARRED,
            ),
        ):
            _check_draw_receipt(
                label,
                one,
                declared[draw],
                stream,
                weights["starting"],
                taken,
                list(range(1, last)),
            )
        drawn = _draw_all(main, declared, weights["starting"])
        _check_draws(person, main, drawn)
        for run in people.keys() - {"main"}:
            # Controls have no receipt. Their own classes must give their own winners.
            again = _draw_all(people[run], declared, weights["starting"])
            _check_draws(tables[run], people[run], again, run)
        shares = {run: _who_groups(one, home, high_pay) for run, one in people.items()}
    else:
        declared = None
        _check_receipt(
            receipt, counts[0] / counts[1], people["main"], weights["starting"]
        )
        for run, table in tables.items():
            _check_only_draw(
                table,
                people[run],
                counts[0] / counts[1],
                weights["starting"],
                run,
                receipt if run == "main" else None,
            )
        home = _homes(person, household)
        shares = {
            run: _share_groups(table, household, home, people[run], high_pay)
            for run, table in tables.items()
        }
    runs = {
        run: _marks(people[run], shares[run], weights, counts, run, declared)
        for run in tables
    }
    if who:
        chance, p20 = _chance(main, shares["main"], declared, weights, drawn)
        runs["main"]["P20"] = {"verdict": _verdict(p20), "lines": p20}
        if generator.SPLIT_MOTHERS:
            for name in FAMILY_LIMITS:
                runs["main"][name] = {
                    "verdict": _family_verdict(name, main, weights["calibrated"]),
                    "lines": [],
                }
    holds_people = _by_cell(people["main"], weights["starting"]) > 0
    # With two job draws, class 1 holds the first one's winners and class 2 the rest.
    alone = (1, 2) if who else (1,)
    first = [
        (
            sum(item["available"] for item in row["classes"] if item["class"] in alone),
            row["wanted"],
        )
        for row, held in zip(receipt["cells"], holds_people, strict=True)
        if held
    ]

    def cells(found):
        return [
            {
                **{name: row[name] for name in ("cell", "rate", "wanted", "got")},
                "classes": [
                    {name: item[name] for name in ("class", "available", "taken")}
                    for item in row["classes"]
                ],
            }
            for row in found["cells"]
        ]

    members = _who_members(people["main"]) if who else _members(person, people["main"])
    compared = WHO_COMPARED if who else COMPARED
    report = {
        "notice": INTERNAL_NOTICE
        if internal
        else VERDICTS_NOTICE
        if who
        else WITHHELD_NOTICE,
        **({"state": state} if who else {}),
        "marks": {
            name: {
                **mark,
                "runs": {
                    run: marks[name] for run, marks in runs.items() if name in marks
                },
            }
            for name, mark in (WHO_MARKS if who else MARKS).items()
            if name in runs["main"]
        },
        **({"against_chance": chance} if who else {}),
        "against_random": None if controls is None else _against_random(runs, compared),
        "order": None
        if controls is None
        else _order(runs, compared, WHO_SAME_ORDER if who else SAME_ORDER),
        "first_class": (WHO_FIRST_CLASS if who else FIRST_CLASS).format(
            count=sum(available >= wanted for available, wanted in first)
        ),
        "aimed_at": AIMED_AT,
        "cells": cells(receipt),
        **(
            {
                "first_draw_cells": cells(first_receipt),
                "main_work_cells": cells(main_work_receipt),
            }
            if who
            else {}
        ),
        "groups": _who_group_figures(people["main"], members, weights["calibrated"])
        if who
        else _groups(person, people["main"], members, weights["calibrated"]),
        "limits_of_the_count": [*LIMITS, *(WHO_LIMITS if who else ())],
    }
    if controls is not None and UNEMPLOYMENT_FLAG in person:
        report["limits_of_the_count"].append(
            "This report uses the main run's starting and calibrated weights for "
            "both controls. With the unemployment step on, the controls' own "
            "calibrated weights can differ."
        )
    if who:
        for name, draw in (("A_first_draw", "first"), ("A_main_work", "main")):
            mark = report["marks"][name]
            mark["label"] = mark["label"].format(count=len(declared[draw].names))
        if state == SELF_INCOME:
            # Keep the overall I verdict in each run. Do not release separate
            # pay results for men and women, even in the internal version.
            for run in report["marks"]["I"]["runs"].values():
                run["lines"] = []
            report["marks"]["side_people"]["label"] = (
                "Employees with side work identified from signed US records."
            )
            # The rules do get self-employment in this state.
            report["limits_of_the_count"].remove(WHO_LIMITS[0])
            report["limits_of_the_count"].append(
                "Earned income is Belgian pay plus mapped gross income. A donor loss alone confers no work status."
            )
            return public_copy(report, WHO_PUBLIC)
        if not internal:
            return public_copy(report, WHO_PUBLIC)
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
    if set(person["person_id"]).symmetric_difference(ids):
        raise ValueError("The weights and the person table hold other people.")
    found = table.iloc[ids.get_indexer(person["person_id"])]
    return found["starting"].to_numpy(), found["calibrated"].to_numpy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name, text in {
        "--person": "Parquet: the person table on be.family_benefits",
        "--household": "Parquet: the household table on be.family_benefits",
        "--weights": "Parquet: person_id, starting and calibrated",
        "--rates": "JSON: the name and value of each of the 360 job rows, and of "
        "the rows of the other two draws if the build says who is self-employed",
        "--receipt": "JSON: be.jobs.choose's receipt",
        "--earnings-bands": "JSON: earnings_bands.json, for its annual factor",
    }.items():
        parser.add_argument(name, type=Path, required=True, help=text)
    for name, text in {
        "--first-receipt": "JSON: be.jobs.choose_women's receipt",
        "--main-work-receipt": "JSON: be.self.choose's receipt",
    }.items():
        parser.add_argument(
            name,
            type=Path,
            help=f"{text}. Only for a build that says who is self-employed",
        )
    for run in JOB_RUNS:
        parser.add_argument(
            f"--{run.replace('_', '-')}",
            type=Path,
            help=f"Parquet: the person table of the {run} run. Give both or neither",
        )
    parser.add_argument(
        "--state",
        choices=(SELF_OFF, SELF_WHO, SELF_INCOME),
        required=True,
        help="The self-employment state of the build. The "
        "tables are checked against it",
    )
    parser.add_argument(
        "--internal",
        action="store_true",
        help=f"Include figures for fewer than {SMALLEST_GROUP} surveyed people. "
        "Family-size comparisons still give verdicts only. The file is private",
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
        state=args.state,
        internal=args.internal,
        first_receipt=args.first_receipt and json.loads(args.first_receipt.read_text()),
        main_work_receipt=args.main_work_receipt
        and json.loads(args.main_work_receipt.read_text()),
    )
    # Mode "x" also refuses a file that appeared since the first check.
    with args.out.open("x") as out:
        out.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
