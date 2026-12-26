#!/usr/bin/env python
"""Where the draw's excess of loans without college comes from (microcosm#1073).

Test copy only, never merged. A diagnosis after the hold-out failed: no limit,
no verdict, and nothing here changes the draw. It imports
``experiments/check_1073_loans_by_attainment.py`` and draws its arm "new" again
with the same five seeds. First the nine distances have to come out as in that
check's log. If one doesn't, it stops and splits nothing.

People without college live in homes of two kinds (no adult with college, or a
couple of which one went), by the reference person's age (under 40, from 40).
In each of these cells the share with an own loan is A times B:

- A, the share who live in a home with federal education debt. That is the
  first forest alone.
- B, the share of those who have an own loan. That is the second forest, the
  debt it is given, and the rules after it.

So the excess is (A new - A survey) times B survey, plus A new times
(B new - B survey), summed over the cells, with nothing left over.

A second arm, "new" with ``attainment_rules=False``, shows the graduate share of
own dollars before the rule for people below a bachelor's degree.

The log is public: it gets distances in the survey's standard errors (SE) and
parts of the excess, and no share of people and no dollar.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

_CHECK = (
    Path(__file__).resolve().parents[2]
    / "experiments"
    / "check_1073_loans_by_attainment.py"
)
_spec = importlib.util.spec_from_file_location("check_1073", _CHECK)
check = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = check
_spec.loader.exec_module(check)

#: The nine distances of run 51901995549, as its log prints them.
OLD_LOG = {
    "1 no_college": "+2.72",
    "1 some_college_or_associates": "-1.08",
    "1 bachelors": "-0.99",
    "1 graduate_or_professional": "-1.23",
    "3 no_college": "+3.95",
    "3 some_college_or_associates": "+0.62",
    "3 bachelors": "+0.84",
    "3 graduate_or_professional": "-1.88",
    "2": "+2.47",
}
#: From the same log: the graduate share of own dollars after the rule, pp.
OLD_GRADUATE_ERROR = "-5.616"
MEASURE = "1 no_college"
GRADUATE = "graduate share of own dollars"
KINDS = ("no adult with college", "mixed couple")
AGES = ("under 40", "from 40")
CELLS = tuple(f"{kind}, {age}" for kind in KINDS for age in AGES)
#: Rows to print, each with the cells it adds up.
ROWS = {
    **{cell: (number,) for number, cell in enumerate(CELLS)},
    "no adult with college": (0, 1),
    "mixed couple": (2, 3),
    "under 40": (0, 2),
    "from 40": (1, 3),
    "all": (0, 1, 2, 3),
}
#: Below this many survey families with debt in a row, the log says "few".
FEW = 30


def over(top, bottom):
    """``top / bottom``, and 0 where nobody is counted."""

    top, bottom = np.asarray(top, dtype=float), np.asarray(bottom, dtype=float)
    return np.divide(top, bottom, out=np.zeros(top.shape), where=bottom > 0)


def count(homes, loans):
    """People without college, one row per home and one column per cell.

    ``people``: all of them; ``debt``: in a home with federal education debt;
    ``own``: with an own loan; ``child`` and ``plus``: in a home with a child's
    own loan, and with Parent PLUS.
    """

    no_college = check._attainment_groups()["no_college"]
    reference = np.isin(homes.reference_class, no_college)
    partner = np.isin(homes.partner_class, no_college)
    college = (homes.reference_class > max(no_college)) | (
        homes.partner_class > max(no_college)
    )
    older = homes.reference_age >= 40
    number = 2 * college.astype(int) + older.astype(int)
    here = (number[:, None] == np.arange(len(CELLS))[None, :]).astype(float)
    persons = reference.astype(float) + partner.astype(float)

    def holds(name):
        return loans[name].to_numpy(dtype=float) > 0

    debt = holds(check.SCF_EDUCATION_DEBT_TOTAL_TARGET)
    own = (reference & (homes.reference_own > 0)).astype(float) + (
        partner & (homes.partner_own > 0)
    ).astype(float)
    if (own > 0)[~debt].any():
        raise ValueError("an own loan in a home without federal education debt.")
    values = {
        "people": persons,
        "debt": persons * debt,
        "own": own,
        "child": persons * holds("child_federal_student_loan_balance"),
        "plus": persons * holds("federal_parent_plus_loan_balance"),
    }
    return {
        name: (homes.weight * value)[:, None] * here for name, value in values.items()
    }


def split(survey, new, *, debt_first=True):
    """The first and the second forest's part of the excess in each cell.

    Both tables hold sums over homes, the cells on the last axis. The two parts
    add up to the excess in the share with an own loan, whichever goes first.
    """

    people = survey["people"]
    weight = people / people.sum(axis=-1, keepdims=True)
    a_survey, a_new = (over(t["debt"], t["people"]) for t in (survey, new))
    b_survey, b_new = (over(t["own"], t["debt"]) for t in (survey, new))
    if debt_first:
        return (
            weight * (a_new - a_survey) * b_survey,
            weight * a_new * (b_new - b_survey),
        )
    return weight * (a_new - a_survey) * b_new, weight * a_survey * (b_new - b_survey)


def pooled(table, cells):
    """The table with ``cells`` taken together."""

    return {
        name: v[..., list(cells)].sum(-1, keepdims=True) for name, v in table.items()
    }


def hand_check():
    """Ten people: two in debt and one with a loan, against four and three."""

    survey = {
        "people": np.array([10.0]),
        "debt": np.array([2.0]),
        "own": np.array([1.0]),
    }
    new = {"people": np.array([10.0]), "debt": np.array([4.0]), "own": np.array([3.0])}
    first = [float(part[0]) for part in split(survey, new)]
    last = [float(part[0]) for part in split(survey, new, debt_first=False)]
    if not (np.allclose(first, [0.10, 0.10]) and np.allclose(last, [0.15, 0.05])):
        raise ValueError(f"the split is wrong: {first}, {last}")


def draws_of_new(donor, *, rules=True):
    """The arm "new" under the five seeds, with or without the two rules."""

    draw = check.draw_scf_education_debt_households

    def without_rules(*args, **options):
        return draw(*args, **{**options, "attainment_rules": False})

    check.draw_scf_education_debt_households = draw if rules else without_rules
    try:
        for seed in check.SEEDS:
            drawn = check.draw_arm(
                donor,
                "new",
                seed=seed,
                folds=check.FOLDS,
                n_estimators=check.N_ESTIMATORS,
            )
            if ("holder_by_fallback" in drawn.columns) != rules:
                raise ValueError("the rules aren't as asked.")
            print(
                f"drawn: seed {seed}, new{'' if rules else ' without rules'}",
                flush=True,
            )
            yield drawn
    finally:
        check.draw_scf_education_debt_households = draw


def main() -> int:
    hand_check()
    print(f"module {check.education_debt.__file__}", flush=True)
    donor = check.load_donor()
    homes = check.survey_homes(donor, donor)
    survey = check.values(homes)
    se = check.family_draws(homes).std(ddof=1).to_dict()
    unit = se[MEASURE]

    # The survey's side of the split, before any draw.
    rows = {"survey": count(homes, donor)}
    total = {name: v.sum(axis=0) for name, v in rows["survey"].items()}
    if not np.isclose(total["own"].sum() / total["people"].sum(), survey[MEASURE]):
        raise ValueError("the cells don't add up to the survey's measure 1.")
    if any(np.abs(part).max() > 0 for part in split(total, total)):
        raise ValueError("the survey differs from itself.")

    # The same draws as in the old log, or nothing.
    drawn = list(draws_of_new(donor))
    placed = [check.survey_homes(donor, d, graduate_rule=True) for d in drawn]
    by_seed = [check.values(h) for h in placed]
    means = {name: float(np.mean([v[name] for v in by_seed])) for name in survey}
    away = check.distances(means, survey, se)
    print("\nThe nine distances, now and in the old log:")
    for name, old in OLD_LOG.items():
        now = f"{away[name]:+.2f}"
        print(f"  {name}: {now} ({old}) {'same' if now == old else 'DIFFERENT'}")
    if set(away) != set(OLD_LOG) or any(
        f"{away[name]:+.2f}" != old for name, old in OLD_LOG.items()
    ):
        print("Not the same draws: nothing is split.")
        return 1

    # Sums over homes, for the survey and each seed; and the same over 1,000
    # draws of whole families, the ones that family_draws takes.
    for number, (h, d) in enumerate(zip(placed, drawn, strict=True)):
        rows[number] = count(h, d)
    seeds = range(len(drawn))
    sums = {
        key: {name: v.sum(axis=0) for name, v in table.items()}
        for key, table in rows.items()
    }
    families, code = np.unique(homes.family, return_inverse=True)
    n = len(families)
    times = np.random.default_rng(1).multinomial(
        n, np.full(n, 1.0 / n), size=check.FAMILY_DRAWS
    )

    def by_family(values):
        return np.column_stack(
            [np.bincount(code, weights=column, minlength=n) for column in values.T]
        )

    again = {
        key: {name: times @ by_family(v) for name, v in table.items()}
        for key, table in rows.items()
    }
    own_se = (
        again["survey"]["own"].sum(axis=1) / again["survey"]["people"].sum(axis=1)
    ).std(ddof=1)
    if not np.isclose(own_se, unit):
        raise ValueError("not the standard error of the check.")
    debt_families = [
        len(np.unique(homes.family[rows["survey"]["debt"][:, list(cells)].sum(1) > 0]))
        for cells in ROWS.values()
    ]

    def parts(tables, **options):
        """Both parts, mean over the seeds, in the unit of the +2.72."""

        both = [split(tables["survey"], tables[k], **options) for k in seeds]
        return [
            np.mean([pair[side] for pair in both], axis=0) / unit for side in (0, 1)
        ]

    debt_part, own_part = parts(sums)
    excess = float((debt_part + own_part).sum())
    if not np.isclose(excess, away[MEASURE]):
        raise ValueError("the parts don't add up to the excess.")
    debt_noise, own_noise = parts(again)

    print(
        f"\nMeasure 1 without college is {excess:+.2f} SE too high. Its parts in the "
        "same SE\n(they add up to it), each with its standard error over the families, "
        "and as a share\nof the whole excess. A: lives in a home with federal debt, the "
        "first forest.\nB: has an own loan there, the second forest and the rules after "
        "it."
    )
    for (row, cells), few in zip(ROWS.items(), debt_families, strict=True):
        cells = list(cells)
        text = []
        for name, part, noise in (
            ("A", debt_part, debt_noise),
            ("B", own_part, own_noise),
            ("both", debt_part + own_part, debt_noise + own_noise),
        ):
            size = part[cells].sum()
            spread = noise[:, cells].sum(axis=1).std(ddof=1)
            text.append(
                f"{name} {size:+.2f} (+-{spread:.2f}) {100 * size / excess:+.0f}%"
            )
        print(f"  {row}: {'; '.join(text)}{'  few families' if few < FEW else ''}")

    print("\nThe same split taken in other ways, A and B as shares of the excess:")
    other = parts(sums, debt_first=False)
    print(
        "  the second forest first: "
        + ", ".join(
            f"{name} {100 * part.sum() / excess:+.0f}%"
            for name, part in zip("AB", other, strict=True)
        )
    )
    everybody = {key: pooled(table, ROWS["all"]) for key, table in sums.items()}
    print(
        "  all homes in one cell: "
        + ", ".join(
            f"{name} {100 * part.sum() / excess:+.0f}%"
            for name, part in zip("AB", parts(everybody), strict=True)
        )
    )
    for k in seeds:
        a, b = (part.sum() / unit for part in split(sums["survey"], sums[k]))
        print(f"  seed {check.SEEDS[k]} alone, in SE: A {a:+.2f}, B {b:+.2f}")

    print(
        "\nEach factor by itself, new against the survey, in the SE of the survey's own "
        "value.\nA and B as above; among people without college in a home with debt: a "
        "child's\nown loan there, Parent PLUS there."
    )
    for (row, cells), few in zip(ROWS.items(), debt_families, strict=True):
        text = []
        for name, top, bottom in (
            ("A", "debt", "people"),
            ("B", "own", "debt"),
            ("child's loan", "child", "debt"),
            ("Parent PLUS", "plus", "debt"),
        ):

            def value(table, top=top, bottom=bottom, cells=cells):
                joined = pooled(table, cells)
                return over(joined[top], joined[bottom])[..., 0]

            spread = value(again["survey"]).std(ddof=1)
            gap = np.mean([value(sums[k]) for k in seeds]) - value(sums["survey"])
            text.append(f"{name} {gap / spread:+.2f}" if spread > 0 else f"{name} none")
        print(f"  {row}: {', '.join(text)}{'  few families' if few < FEW else ''}")
    sys.stdout.flush()

    # The graduate dollars: the same forests without the two rules.
    after = check.survey_homes(donor, donor, graduate_rule=True)
    survey_after = check.values(after)[GRADUATE]
    after_se = check.family_draws(after).std(ddof=1)[GRADUATE]
    before = []
    total_debt = check.SCF_EDUCATION_DEBT_TOTAL_TARGET
    for old, bare in zip(drawn, draws_of_new(donor, rules=False), strict=True):
        if not np.array_equal(old[total_debt].to_numpy(), bare[total_debt].to_numpy()):
            print("Not the same forests: nothing about graduate dollars.")
            return 1
        before.append(check.values(check.survey_homes(donor, bare))[GRADUATE])
    error = f"{100 * (means[GRADUATE] - survey_after):+.3f}"
    print("\nGraduate share of own dollars, new against the survey, in SE:")
    print(f"  the error after the rule is the old log's: {error == OLD_GRADUATE_ERROR}")
    print(
        "  before the rule, against the survey as it is: "
        f"{(np.mean(before) - survey[GRADUATE]) / se[GRADUATE]:+.2f}"
    )
    print(
        "  after the rule, against the survey after the rule: "
        f"{(means[GRADUATE] - survey_after) / after_se:+.2f}"
    )
    print("\nDone: a diagnosis, without a limit or a verdict.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
