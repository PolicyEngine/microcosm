#!/usr/bin/env python
"""How far does a right draw miss the survey by chance (microcosm#1073)?

Test copy only, never merged. No verdict on any draw. The hold-out compares a
draw with the survey its forests learned from, so a right draw scatters by less
than the survey's standard error (SE). How much less depends on the forests, so
this runs the whole hold-out on made-up surveys in which the loans are known to
be right. The families, their weights and their features are the survey's.

- World "forest": every family's loans are one draw of the arm "new" itself, so
  the forests can learn exactly this kind of truth.
- World "kinds": every family has the loans of a random family of the same kind
  (education of both adults, over or under 40, an adult child or none), so each
  kind keeps the survey's own rates.

A family's five rows get the loans of one draw or one family, as in the survey.
Each made-up survey is then held out as in the check: five folds, five seeds,
100 trees. In half the "forest" worlds the second step is also given the made-up
survey's own debts, as in run 51964016928.

``copy`` does the same with no forest: loans of another family of the same kind
from the other folds, on the survey itself, one donor for a family's five rows
or one for each row.

    right_draw.py copy
    right_draw.py worlds STREAM MINUTES

The log is public. It gets distances in SE, no share of people and no dollar.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "second_step", Path(__file__).with_name("second_step.py")
)
step = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = step
_spec.loader.exec_module(step)
check, TOTAL = step.check, step.TOTAL

LOANS = [
    TOTAL,
    *check.education_debt.SCF_EDUCATION_DEBT_COMPOSITION_TARGETS,
    "head_federal_student_loan_balance",
    "spouse_federal_student_loan_balance",
    "child_federal_student_loan_balance",
    "federal_parent_plus_loan_balance",
]
NAMES = (*check.main_measures(), "2")


class Survey:
    """Row numbers of each family's five rows, and the family's kind."""

    def __init__(self, donor):
        self.donor = donor
        families, code = np.unique(donor["yy1"].to_numpy(), return_inverse=True)
        place = donor["implicate"].to_numpy(dtype=int) - 1
        self.rows = np.full((len(families), 5), -1)
        self.rows[code, place] = np.arange(len(donor))
        if len(donor) != 5 * len(families) or (self.rows < 0).any():
            raise ValueError("a family doesn't have five rows.")
        first = donor.iloc[self.rows[:, 0]]
        self.weight = first["scf_weight"].to_numpy(dtype=float)
        group = np.full(6, -1)
        for number, classes in enumerate(check._attainment_groups().values()):
            group[list(classes)] = number
        reference = first["reference_person_education"].to_numpy(dtype=int)
        partner = first["partner_education"].to_numpy(dtype=int)
        both = 5 * group[reference] + np.where(partner < 0, 0, group[partner] + 1)
        self.kind = 2 * both + (first["age"].to_numpy(dtype=float) >= 40)
        child = first["adult_children_in_household"].to_numpy(dtype=float) > 0
        self.kind_with_child = 2 * self.kind + child

    def table(self, loans, numbers):
        """The donor table with the loans of the rows ``numbers`` (family x 5)."""

        made = self.donor.copy()
        values = loans[LOANS].to_numpy(dtype=float)[numbers]
        out = np.empty((len(made), len(LOANS)))
        out[self.rows.ravel()] = values.reshape(-1, len(LOANS))
        made[LOANS] = out
        return made

    def others(self, rng, kind, fold=None):
        """For each family another of its kind, by weight, from other folds."""

        chosen = np.arange(len(kind))
        for number in np.unique(kind):
            members = np.flatnonzero(kind == number)
            if fold is None:
                groups = [(members, members)]
            else:
                groups = [
                    (members[fold[members] == k], members[fold[members] != k])
                    for k in np.unique(fold[members])
                ]
            for to, source in groups:
                if len(source):
                    p = self.weight[source] / self.weight[source].sum()
                    chosen[to] = rng.choice(source, size=len(to), p=p)
        return chosen


def judge(survey_table):
    """The survey's side of the check: values and standard errors."""

    homes = check.survey_homes(survey_table, survey_table)
    return check.values(homes), check.family_draws(homes).std(ddof=1).to_dict()


def miss(survey_table, drawn, survey, se):
    """The nine distances of one seed's draw."""

    value = check.values(check.survey_homes(survey_table, drawn, graduate_rule=True))
    return [(value[name] - survey[name]) / se[name] for name in NAMES]


def copy_worlds(survey, tries=400):
    """No forest: right by construction, and centred on this very survey."""

    donor = survey.donor
    value, se = judge(donor)
    rng = np.random.default_rng(1073)
    for label, donors in (("one donor a family", 1), ("one donor a row", 5)):
        result = np.empty((tries, len(check.SEEDS), len(NAMES)))
        for i in range(tries):
            for k in range(len(check.SEEDS)):
                fold = rng.permutation(len(survey.kind)) % check.FOLDS
                chosen = np.column_stack(
                    [survey.others(rng, survey.kind, fold) for _ in range(donors)]
                )
                chosen = np.broadcast_to(chosen, (len(chosen), 5))
                numbers = survey.rows[chosen, np.arange(5)]
                result[i, k] = miss(donor, survey.table(donor, numbers), value, se)
        mean = result.mean(axis=1)
        for name, row in (
            ("spread of the five seeds' mean", mean.std(axis=0, ddof=1)),
            ("its mean", mean.mean(axis=0)),
            ("spread of one seed", result.std(axis=1, ddof=1).mean(axis=0)),
        ):
            print("COPY", json.dumps([label, name, np.round(row, 3).tolist()]))
        sys.stdout.flush()


def world(survey, name, stream, number):
    """One made-up survey, held out as in the check."""

    base = 10_000_000 + 100_000 * stream + 100 * number
    if name == "forest":
        truth = check.draw_arm(
            survey.donor,
            "new",
            seed=base + 90,
            folds=check.FOLDS,
            n_estimators=check.N_ESTIMATORS,
        )
        numbers = np.repeat(survey.rows[:, [0]], 5, axis=1)
    else:
        truth = survey.donor
        chosen = survey.others(np.random.default_rng(base), survey.kind_with_child)
        numbers = survey.rows[chosen]
    made = survey.table(truth, numbers)
    value, se = judge(made)
    result = {"world": name, "stream": stream, "number": number}
    if not all(se[name] > 0 for name in NAMES):
        return {**result, "seeds": None}
    seeds = [base + 10 * k for k in range(len(check.SEEDS))]
    result["seeds"] = [
        miss(
            made,
            check.draw_arm(
                made,
                "new",
                seed=seed,
                folds=check.FOLDS,
                n_estimators=check.N_ESTIMATORS,
            ),
            value,
            se,
        )
        for seed in seeds
    ]
    if name == "forest" and number % 4 == 0:
        result["own_debts"] = [
            miss(
                made,
                step.second_step_on(made, made[TOTAL], seed=seed, name="own"),
                value,
                se,
            )
            for seed in seeds
        ]
    for key in ("seeds", "own_debts"):
        if key in result:
            result[key] = np.round(result[key], 3).tolist()
    return result


def main(arguments):
    donor = check.load_donor()
    survey = Survey(donor)
    same = survey.table(donor, survey.rows)
    if not same[LOANS].equals(donor[LOANS].astype(float)):
        raise ValueError("the survey's own loans don't come back.")
    print("NAMES", json.dumps(NAMES), flush=True)
    if arguments[0] == "copy":
        copy_worlds(survey)
        return 0
    stream, minutes = int(arguments[1]), float(arguments[2])
    start, number = time.monotonic(), 0
    while time.monotonic() - start < 60 * minutes:
        name = "kinds" if number % 2 else "forest"
        print("WORLD", json.dumps(world(survey, name, stream, number)), flush=True)
        number += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
