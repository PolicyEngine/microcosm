#!/usr/bin/env python3
"""Check, before a build, whether US records can say who is a Belgian pensioner.

``pension_counts`` takes raw US survey tables and returns one dictionary: the marks,
which were fixed before any count, and the class sizes behind them. In each sex and age
band it takes the US share of people with a record and applies it to Belgium's
residents. ``main`` reads the files named on its command line and writes one JSON file.

Belgium's counts come in ``rates``, by the names of the step's own rows.
We add the marital groups before comparing sexes and ages. The totals in the marks
are typed, each with its source.

Figures for fewer than ``SMALLEST_GROUP`` surveyed people are withheld, unless
``--internal`` asks for everything. Every verdict is worked out on the full figures.
``Book`` and ``withhold`` do that for ``report_be_pensions`` too.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations, product
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from microcosm.frame.transport import _PEMLR
from tools.build_be_transport_graph import REGIONS
from tools.generate_be_target_references import (
    PENSION_AGES,
    PENSION_RESIDENTS_CONTRACT,
    PENSIONERS_CONTRACT,
    pension_residents_name,
    pension_row_pairs,
    pensioners_name,
)
from tools.report_be_jobs import (
    INTERNAL_NOTICE,
    NOT_MEASURED,
    SMALLEST_GROUP,
    WITHHELD,
    WITHHELD_NOTICE,
)
from tools.report_be_work_income import one_per_person, within

PASSED, FAILED, NO_LIMIT = "passed", "failed", "no limit yet"
#: Below this, a number is zero but for rounding.
ROUNDING = 1e-7
#: How many ways to add up a set of figures the check for small groups tries.
MOST_CHOICES = 20_000
SEXES = ("female", "male")
#: Name, first age, first age of the next band.
BANDS = tuple((name, first, upper) for name, _, first, upper in PENSION_AGES)
PENSIONSTAT = "PensionStat (Federal Pensions Service and Sigedis), January 2025"
STATBEL = "Statbel, residents on 1 January 2025"
#: US records that stand for a Belgian pension.
RECORDS = ("retirement", "survivor", "no_reason")
RECORD_VALUES = ("none", *RECORDS, "dependent")
CLASSES = {
    1: "65 and over, with a record",
    2: "65 and over, without a record",
    3: "65 and over, a dependent's record",
    11: "60 to 64, no job, not employed, with a record",
    12: "60 to 64, no job, not employed, without a record",
    13: "60 to 64, no job, employed, with a record",
    14: "60 to 64, no job, employed, without a record",
    15: "60 to 64, a job, with a record",
    16: "60 to 64, a job, without a record",
    99: "60 to 64, barred",
}
#: The classes of people whom the US records alone would make pensioners.
RECORD_CLASSES = (1, 11, 13, 15)
BARRED = 99
#: Raw columns of the US person table.
RAW = ("RESNSS1", "RESNSS2", "SS_VAL", "PEMLR")
LINEAGE = ("source_year", "source_household_id", "source_person_id")
#: The raw values that every copy of one person must share.
SAME_IN_COPIES = ("age", "is_female", *RAW)
TOTAL, WITHOUT_CIVIL_SERVICE = 2_405_321, 2_222_763
MARKS = {
    "A": {
        "label": "Pensioners from 60, by the US records alone",
        "unit": "people, with the distance and the limit in percent",
        "passes_if": f"Within 5% of {TOTAL:,}",
        "if_it_misses": "Report",
        "source": PENSIONSTAT,
        "note": f"{WITHOUT_CIVIL_SERVICE:,} leaves out 182,558 people with only a "
        "civil-service pension. It has no limit.",
    },
    "B": {
        "label": "The share of residents from 60 who are pensioners, by sex",
        "unit": "percent, with the distance and the limit in points",
        "passes_if": "Within 5 points",
        "if_it_misses": "Report",
        "source": f"{PENSIONSTAT}, over {STATBEL}",
    },
    "C": {
        "label": "The share of residents who are pensioners, by sex and age band",
        "unit": "percent, with the distance and the limit in points",
        "passes_if": "Within 10 points in each of the 12 cells",
        "if_it_misses": "Report",
        "source": f"{PENSIONSTAT}, over {STATBEL}",
    },
    "D": {
        "label": "Pensioners from 65 by the US records alone, over Belgium's, by sex",
        "unit": "percent of the Belgian number",
        "passes_if": "At least 70%",
        "if_it_misses": "The step stops",
        "source": PENSIONSTAT,
    },
    "E": {
        "label": "Copies of one US person",
        "unit": "people of whom two copies differ",
        "passes_if": "All copies have the same raw values",
        "if_it_misses": "Stop",
        "source": None,
    },
}
NO_JOB = (
    "These records hold no Belgian job and no region. So nobody has a job here, and "
    "codes 11 to 14 are too large."
)
STARTING = (
    "Starting weights treat each surveyed household alike, as be.create does. Here "
    "they add up to the same number of people as the US weights."
)
TWO_FILES = (
    "Class sizes at starting weights are always withheld here. The report after a build "
    "counts the same people at the same weights, so the two files together could give "
    "the size of a small group."
)
UNCOVERED = (
    "No rule covers people with a reason and no dollars. If there is even one, no mark "
    "is measured."
)
RECORD_RULE = (
    "Reason 1 is retirement, 3 and 5 are survivor, 4, 6 and 7 are dependent. Reason 8, "
    "or dollars with no reason, is no_reason. The first that applies wins. Somebody "
    "whose only reason is 2, disability, has no record. A barred person counts as "
    "somebody without a pension, with a record or without."
)


# ---------------------------------------------------------------------------
# Figures, verdicts and small groups
# ---------------------------------------------------------------------------


@dataclass
class Figure:
    """A figure at any weights, and the people behind it.

    ``behind`` gives groups for each measure, such as people or euros of tax. Only
    figures of one measure can be subtracted from each other.
    """

    at: Callable
    behind: dict


def total(values, among, measure, scale=1.0):
    """The weighted sum of ``values``. It rests on the people whose value isn't zero."""
    held = among & (values != 0)
    return Figure(
        lambda weights: float(scale * (weights * values)[held].sum()), {measure: [held]}
    )


def number(who):
    return total(np.ones(len(who)), who, "people")


def share(counted, among):
    """The percentage of ``among`` who are ``counted``. None if nobody is there."""

    def at(weights):
        whole = weights[among].sum()
        return float(100 * weights[among & counted].sum() / whole) if whole else None

    return Figure(at, {"people": [among & counted, among & ~counted]})


def ratio(above, below, among, measures, scale=1.0):
    """One weighted sum over another, or None over zero."""

    def at(weights):
        whole = (weights * below)[among].sum()
        if not whole:
            return None
        return float(scale * (weights * above)[among].sum() / whole)

    behind = defaultdict(list)
    for measure, values in zip(measures, (above, below), strict=True):
        behind[measure].append(among & (values != 0))
    return Figure(at, dict(behind))


def _verdict(rule, model, distance, published, limit):
    if rule is None:
        return None
    if model is None:
        return NOT_MEASURED
    if rule == "no limit yet":
        return NO_LIMIT

    def between():
        return within(limit[0], model) and within(model, limit[1])

    good = {
        "distance": lambda: within(distance, limit),
        "at most": lambda: within(model, limit),
        "at least": lambda: within(limit, model),
        "between": between,
        "outside": lambda: not between(),
        # The rates are stated to the thousandth of a percent.
        "same to 0.001": lambda: abs(round(model, 3) - published) < 1e-9,
    }[rule]()
    return PASSED if good else FAILED


class Book:
    """Writes lines at the main weights, and keeps who is behind each figure."""

    def __init__(self, weights, main, other=None):
        self.weights, self.main, self.other = weights, main, other
        self.entries = []

    def keep(self, holder, keys, behind):
        self.entries.append((holder, keys, behind))

    def also(self, groups, measure="people"):
        """Groups that no line shows, but that a subtraction must not give either.

        Two small groups count together too: a subtraction may give their sum.
        """
        small = [group for group in groups if 0 < group.sum() < SMALLEST_GROUP]
        self.keep(None, (), {measure: list(groups)})
        if small:
            self.keep(None, (), {measure: [np.logical_or.reduce(small)]})

    def line(
        self, name, figure, *, published=None, apart=None, rule=None, limit=None, **more
    ):
        """One figure. ``apart`` says how its distance counts: percent or points."""
        model = figure.at(self.weights[self.main])
        distance = None
        if model is not None and published is not None and apart is not None:
            distance = {
                "percent": lambda: 100 * abs(model / published - 1),
                "points": lambda: abs(model - published),
            }[apart]()
        line = {
            "name": name,
            "model": NOT_MEASURED if model is None else model,
            "published": published,
            "distance": distance,
            "limit": limit,
            "verdict": _verdict(rule, model, distance, published, limit),
            **more,
        }
        keys = ["model", "distance"]
        if self.other:
            other = figure.at(self.weights[self.other])
            line[f"at_{self.other}_weights"] = NOT_MEASURED if other is None else other
            keys.append(f"at_{self.other}_weights")
        self.keep(line, keys, figure.behind)
        return line


def mark(text, lines, **more):
    """A mark with its lines and one verdict. A line nobody measured never passes."""
    found = {line["verdict"] for line in lines} - {None}
    if FAILED in found:
        verdict = FAILED
    elif NOT_MEASURED in found or not lines:
        verdict = NOT_MEASURED
    else:
        verdict = next(iter(found)) if len(found) == 1 else None
    return {**text, **more, "verdict": verdict, "lines": lines}


def _blocks(basis):
    """Split a basis, one vector a row, into parts that share no atom."""
    rows = basis.copy()
    done = 0
    for column in range(rows.shape[1]):
        if done == len(rows):
            break
        best = done + int(np.argmax(np.abs(rows[done:, column])))
        if abs(rows[best, column]) <= ROUNDING:
            continue
        rows[[done, best]] = rows[[best, done]]
        rows[done] /= rows[done, column]
        others = np.arange(len(rows)) != done
        rows[others] -= np.outer(rows[others, column], rows[done])
        done += 1
    rows = rows[:done]
    held = np.abs(rows) > ROUNDING
    count, part = connected_components(
        csr_matrix(held.astype(int) @ held.T.astype(int))
    )
    for at in range(count):
        chosen = rows[part == at]
        atoms = held[part == at].any(axis=0)
        yield chosen[:, atoms], atoms


def _rests_on_few(vectors, size):
    """Whether some sum of these vectors rests on fewer people than the limit.

    The sum on fewest people is zero in as many places as it can be. So it is enough to
    try each choice of places that leaves one sum. With too many choices to try, the
    answer is yes, which withholds a figure rather than risk it.
    """
    for basis, atoms in _blocks(vectors):
        people = size[atoms]
        if people.sum() < SMALLEST_GROUP:
            return True
        zeros = len(basis) - 1
        if not zeros:
            continue
        # Atoms that every sum treats alike count as one place.
        lengths = np.linalg.norm(basis, axis=0)
        columns = (basis / lengths).T
        columns *= np.sign(columns[np.arange(len(columns)), _first(columns)])[:, None]
        _, first, place = np.unique(
            columns.round(6), axis=0, return_index=True, return_inverse=True
        )
        columns = columns[first]
        people = np.bincount(place.ravel(), people)
        if comb(len(columns), zeros) > MOST_CHOICES:
            return True
        chosen = columns[np.array(list(combinations(range(len(columns)), zeros)))]
        sums = np.linalg.svd(chosen)[2][:, -1]
        if (((np.abs(sums @ columns.T) > ROUNDING) @ people) < SMALLEST_GROUP).any():
            return True
    return False


def _first(columns):
    """Where each row has its first number that isn't zero."""
    return np.argmax(np.abs(columns) > ROUNDING, axis=1)


class _Shown:
    """What a reader can work out, in one measure, from the figures shown so far.

    ``size`` counts the people in each atom: people who are in exactly the same groups.
    A reader can add and subtract the figures shown, each as often as they like. No
    result may rest on fewer people than the limit. That covers a small group, two
    groups that differ by few people, and a few small groups together.
    """

    def __init__(self, size):
        self.size, self.small = size, size < SMALLEST_GROUP
        self.base = np.zeros((0, len(size)))

    def with_groups(self, vectors):
        """The figures after showing these groups, or None if that gives too much."""
        base = self.base
        for vector in vectors:
            new = vector
            for _ in range(2):
                new = new - (base @ new) @ base
            length = np.sqrt(new @ new)
            if length > 1e-6 * np.sqrt(vector @ vector):
                base = np.vstack([base, new / length])
        if len(base) == len(self.base):
            return base
        # Only a sum that is zero for every large atom can rest on few people.
        left, values, _ = np.linalg.svd(base[:, ~self.small], full_matrices=True)
        rank = int((values > ROUNDING).sum())
        gone = left[:, rank:].T @ base[:, self.small]
        if len(gone) and _rests_on_few(gone, self.size[self.small]):
            return None
        return base


def withhold(entries, count):
    """Write ``WITHHELD`` over figures for small groups, and over those that give one.

    Take the figures in turn. One is shown if none of its groups is small and if no sum
    or difference of all that is shown, with it, rests on a few people. Weights play no
    part, so a figure is shown at both sets of weights or at neither.
    """
    entries = [
        (
            holder,
            keys,
            {
                measure: kept
                for measure, groups in behind.items()
                if (kept := [group for group in groups if group.any()])
            },
        )
        for holder, keys, behind in entries
    ]
    atoms = np.zeros(count, dtype=np.int64)
    for *_, behind in entries:
        for groups in behind.values():
            for group in groups:
                atoms = pd.factorize(atoms * 2 + group)[0]
    size = np.bincount(atoms).astype(float)
    first = np.unique(atoms, return_index=True)[1]
    shown = defaultdict(lambda: _Shown(size))
    for holder, keys, behind in entries:
        if holder is None:
            continue
        after = {}
        for measure, groups in behind.items():
            vectors = [group[first].astype(float) for group in groups]
            after[measure] = shown[measure].with_groups(vectors)
        if any(base is None for base in after.values()):
            for key in keys:
                if holder[key] is not None:
                    holder[key] = WITHHELD
            continue
        for measure, base in after.items():
            shown[measure].base = base


# ---------------------------------------------------------------------------
# Shared with report_be_pensions
# ---------------------------------------------------------------------------


def published_groups(rates):
    """Each regional pair, before pooling any regions or marital groups."""
    groups = {}
    names = set()
    for region, sex, (band, *_), group in pension_row_pairs():
        key = region, sex, band, group.name
        above, below = pensioners_name(*key), pension_residents_name(*key)
        if missing := [name for name in (above, below) if name not in rates]:
            raise ValueError(f"The rates lack {missing}.")
        names.update((above, below))
        pair = float(rates[above]), float(rates[below])
        for value, what in zip(pair, ("pensioners", "residents"), strict=True):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"The rates of {what} must all be above zero.")
        groups[key] = pair
    prefixes = (PENSIONERS_CONTRACT + "__", PENSION_RESIDENTS_CONTRACT + "__")
    if any(name.startswith(prefixes) and name not in names for name in rates):
        raise ValueError("The rates include unexpected pension rows.")
    return groups


def published_counts(rates):
    """Pensioners and residents, each by region, sex and band."""
    return group_totals(published_groups(rates))


def group_totals(groups):
    """Keep the old regional totals for I and the sex and age totals for J."""
    counts = defaultdict(lambda: np.zeros(2))
    for (region, sex, band, _), pair in groups.items():
        counts[region, sex, band] += pair
    totals = np.array(
        [
            counts[region, sex, band]
            for region, sex, (band, *_) in product(REGIONS, SEXES, BANDS)
        ]
    )
    if (totals[:, 0] > totals[:, 1]).any():
        raise ValueError("The rates give a cell more pensioners than residents.")
    return [values.reshape(len(REGIONS), len(SEXES), len(BANDS)) for values in totals.T]


def age_band(age):
    """The band of each person from 60, and -1 for anybody younger."""
    return np.searchsorted([first for _, first, _ in BANDS], age, side="right") - 1


def pension_class(age, record, status, job):
    """The class of each person in the queue: 0 under 60, and 99 for the barred."""
    has = np.isin(record, RECORDS)
    old, young = age >= 65, age < 60
    employed = status == "employed"
    barred = (
        (status == "disabled")
        | (record == "dependent")
        | ((record == "no_reason") & (age < 62))
    )
    from_65 = np.select([has, record == "none"], [1, 2], 3)
    before = np.where(job, 15, np.where(employed, 13, 11)) + ~has
    return np.select([young, old, barred], [0, from_65, BARRED], before)


# ---------------------------------------------------------------------------
# The count
# ---------------------------------------------------------------------------


def _codes(person, name, allowed):
    """Whole survey codes. Refuse a blank and any code that nobody described."""
    values = one_per_person(name, person[name], len(person), signed=True)
    if not np.isin(values, list(allowed)).all():
        raise ValueError(f"{name} holds an unknown code in some rows.")
    return values.astype(int)


def us_records(person):
    """Each person's record, and who has a reason and no dollars."""
    reasons = [_codes(person, name, range(9)) for name in ("RESNSS1", "RESNSS2")]
    dollars = one_per_person("SS_VAL", person["SS_VAL"], len(person)) > 0

    def says(*codes):
        return np.isin(reasons[0], codes) | np.isin(reasons[1], codes)

    any_reason = says(*range(1, 9))
    record = np.select(
        [says(1), says(3, 5), says(4, 6, 7), says(8) | (dollars & ~any_reason)],
        ["retirement", "survivor", "dependent", "no_reason"],
        "none",
    )
    return record, any_reason & ~dollars


def _weights(person, household):
    """Each person's US weight and starting weight. The second needs lineage."""
    ids = pd.Index(household["household_id"])
    home = ids.get_indexer(person["person_household_id"]) if ids.is_unique else None
    if home is None or (home < 0).any():
        raise ValueError("The household table must hold each person's household once.")
    weights = one_per_person(
        "household_weight", household["household_weight"], len(household)
    )
    found = {"us": weights[home]}
    if all(name in person for name in LINEAGE[:2]):
        homes = pd.DataFrame(
            {"home": home, **{name: person[name].to_numpy() for name in LINEAGE[:2]}}
        ).drop_duplicates()
        if homes["home"].duplicated().any():
            raise ValueError(
                "People of one household name different source households."
            )
        if homes.isna().any(axis=None):
            raise ValueError("A source household has no year or no id.")
        copies = homes.groupby(list(LINEAGE[:2]))["home"].transform("size")
        alike = np.zeros(len(household))
        alike[homes["home"]] = 1 / copies
        found["starting"] = alike[home] * found["us"].sum() / alike[home].sum()
    return found


def _differing_copies(person):
    """One row for each surveyed person of whom two copies differ. A blank is a value."""
    keys = [person[name] for name in LINEAGE]
    if any(key.isna().any() for key in keys):
        raise ValueError("A source person has no year or no id.")
    group = person.groupby(list(LINEAGE), sort=False).ngroup()
    differs = np.zeros(len(person), dtype=bool)
    for name in SAME_IN_COPIES:
        kinds = pd.Series(pd.factorize(person[name])[0]).groupby(group.to_numpy())
        differs |= (kinds.transform("nunique") > 1).to_numpy()
    return differs & ~group.duplicated().to_numpy()


def pension_counts(person, household, *, rates, source, internal=False):
    """One dictionary: marks, class sizes and labels. Writes nothing.

    ``person`` and ``household`` are raw US tables. ``rates`` holds the name and value
    of each of the step's rate rows. ``source`` says which records these are. Figures for
    small groups are withheld, unless the report is ``internal``.
    """
    if not {"version", "date"} <= set(source) or not all(source.values()):
        raise ValueError("The source needs a version and a date.")
    count = len(person)
    pensioners, residents = (
        counts.sum(axis=0) for counts in published_counts(rates)
    )  # by sex and band
    weights = _weights(person, household)
    book = Book(weights, "us")
    missing = [name for name in RAW if name not in person]
    uncovered = None
    if not missing:
        record, uncovered = us_records(person)
    measured = uncovered is not None and not uncovered.any()
    lines = {name: [] for name in MARKS}
    cells = NOT_MEASURED
    if measured:
        lines, cells = _measure(person, record, book, pensioners, residents)
    if measured and all(name in person for name in LINEAGE):
        lines["E"] = [
            book.line(
                "people",
                _unweighted(_differing_copies(person)),
                rule="at most",
                limit=0,
            )
        ]
    no_dollars = {"people": NOT_MEASURED, "note": UNCOVERED}
    if uncovered is not None:
        no_dollars["people"] = int(uncovered.sum())
        book.keep(no_dollars, ["people"], {"rows": [uncovered]})
    report = {
        "notice": INTERNAL_NOTICE if internal else WITHHELD_NOTICE,
        "source": dict(source),
        "marks": {name: mark(text, lines[name]) for name, text in MARKS.items()},
        "missing_columns": [
            *missing,
            *(name for name in LINEAGE if name not in person),
        ],
        "a_reason_and_no_dollars": no_dollars,
        "cells": cells,
        "codes": {str(code): who for code, who in CLASSES.items()},
        "notes": [NO_JOB, RECORD_RULE, STARTING, "Every mark uses US weights."],
    }
    if not internal:
        withhold(book.entries, count)
        report["notes"].append(TWO_FILES)
        for cell in cells if cells != NOT_MEASURED else []:
            for row in cell["classes"]:
                for key in row:
                    if (
                        key.endswith("_at_starting_weights")
                        and row[key] != NOT_MEASURED
                    ):
                        row[key] = WITHHELD
    return report


def _unweighted(who):
    return Figure(lambda _: int(who.sum()), {"rows": [who]})


def _measure(person, record, book, pensioners, residents):
    """The lines of marks A to D, and the class sizes of the 12 cells."""
    age = one_per_person("age", person["age"], len(person))
    if person["is_female"].dtype != bool:
        raise ValueError("is_female must be true or false for everybody.")
    sex = np.where(person["is_female"], 0, 1)
    labour = _codes(person, "PEMLR", _PEMLR)
    status = np.array([_PEMLR[code] for code in labour.tolist()], dtype=object)
    code = pension_class(age, record, status, np.zeros(len(person), dtype=bool))
    has, band = np.isin(code, RECORD_CLASSES), age_band(age)
    inside = {
        (at, place): (sex == at) & (band == place)
        for at, place in product(range(len(SEXES)), range(len(BANDS)))
    }

    def applied(chosen, scale):
        """The US share in each of these cells times its Belgian residents, added up."""

        def at(weights):
            people = 0.0
            for cell in chosen:
                found = share(has, inside[cell]).at(weights)
                if found is None:
                    return None
                people += found / 100 * residents[cell]
            return float(people * scale)

        among = np.logical_or.reduce([inside[cell] for cell in chosen])
        return Figure(at, {"people": [among & has, among & ~has]})

    def of(at, first=0):
        return [cell for cell in inside if cell[0] == at and cell[1] >= first]

    everyone = applied(list(inside), 1)
    lines = {
        "A": [
            book.line(
                "from_60",
                everyone,
                published=TOTAL,
                apart="percent",
                rule="distance",
                limit=5,
            ),
            book.line(
                "from_60_beside_the_smaller_count",
                everyone,
                published=WITHOUT_CIVIL_SERVICE,
                apart="percent",
            ),
        ],
        "D": [
            book.line(
                name,
                # Band 1 starts at 65.
                applied(of(at, 1), 100 / pensioners[at, 1:].sum()),
                rule="at least",
                limit=70,
            )
            for at, name in enumerate(SEXES)
        ],
        "B": [
            book.line(
                name,
                applied(of(at), 100 / residents[at].sum()),
                published=float(100 * pensioners[at].sum() / residents[at].sum()),
                apart="points",
                rule="distance",
                limit=5,
            )
            for at, name in enumerate(SEXES)
        ],
        "C": [
            book.line(
                f"{SEXES[cell[0]]}__{BANDS[cell[1]][0]}",
                share(has, among),
                published=float(100 * pensioners[cell] / residents[cell]),
                apart="points",
                rule="distance",
                limit=10,
            )
            for cell, among in inside.items()
        ],
        "E": [],
    }
    for group in (has, ~has):
        for at in range(len(SEXES)):
            book.also([inside[cell] & group for cell in of(at)])
        book.also([among & group for among in inside.values()])
    cells = []
    for (at, place), among in inside.items():
        old = place > 0
        rows = [
            _class_row(book, code == number_, among, str(number_), who)
            for number_, who in CLASSES.items()
            # Nobody has a job here, so nobody is in class 15 or 16.
            if (number_ < 10) == old
        ]
        book.also([among & (code == number_) for number_ in CLASSES])
        if not old:
            holders = np.isin(record, RECORDS) & (code == BARRED)
            rows.append(
                _class_row(book, holders, among, "of_99", "60 to 64, barred, a record")
            )
            book.also([among & (code == BARRED) & ~holders])
        cells.append({"cell": f"{SEXES[at]}__{BANDS[place][0]}", "classes": rows})
    return lines, cells


def _class_row(book, who, among, name, text):
    """One class of one cell: people and percent, at both sets of weights."""
    figures = {"people": number(who & among), "percent": share(who, among)}
    row = {"class": name, "who": text}
    for name_, figure in figures.items():
        for at in ("us", "starting"):
            key = f"{name_}_at_{at}_weights"
            found = figure.at(book.weights[at]) if at in book.weights else None
            row[key] = NOT_MEASURED if found is None else found
            book.keep(row, [key], figure.behind)
    return row


def write_new(path, report):
    """Write one JSON file. Mode "x" also refuses a file that appeared meanwhile."""
    with path.open("x") as out:
        out.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


def add_common_arguments(parser):
    parser.add_argument(
        "--internal",
        action="store_true",
        help=f"Write every figure, also those for fewer than {SMALLEST_GROUP} surveyed "
        "people. The file then isn't for publication",
    )
    parser.add_argument("--out", type=Path, required=True, help="JSON: a new file")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name, text in {
        "--person": f"Parquet: the raw US person table, with {', '.join(RAW)}",
        "--household": "Parquet: the raw US household table, with household_weight",
        "--rates": "JSON: the name and value of each pension rate row",
    }.items():
        parser.add_argument(name, type=Path, required=True, help=text)
    parser.add_argument("--source-version", required=True, help="Which US records")
    parser.add_argument("--source-date", required=True, help="Their date")
    add_common_arguments(parser)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"{args.out} exists already.")
    report = pension_counts(
        pd.read_parquet(args.person),
        pd.read_parquet(args.household),
        rates=json.loads(args.rates.read_text()),
        source={"version": args.source_version, "date": args.source_date},
        internal=args.internal,
    )
    write_new(args.out, report)


if __name__ == "__main__":
    main()
