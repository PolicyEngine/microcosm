#!/usr/bin/env python
"""Which of the draw's two steps is wrong, and what in measure 3 (microcosm#1073).

Test copy only, never merged. A diagnosis after the hold-out failed: no limit,
no verdict, and nothing here changes the draw. It builds on ``split_excess.py``
beside it and on ``experiments/check_1073_loans_by_attainment.py``.

The draw has two steps, each a forest: how much federal education debt a home
has, then who in the home holds it. Two arms, the same five seeds:

- "drawn debts": the arm "new" once more. Its nine distances and the split of
  measure 1 have to come out as in the old logs. If one doesn't, it stops.
- "own debts": the same second step, fitted as in "new", but each home is given
  the debt it has in the survey instead of the first step's draw. What is still
  wrong then is the second step's.

As a control the second step is also given the first step's own draws in the
same way (one seed). That has to return the table of "drawn debts" exactly.

Measure 3 without college, the share of own dollars, is then split into how many
people hold an own loan and how many dollars each holder has.

The log is public: it gets distances in the survey's standard errors (SE) and
parts of an excess, and no share of people and no dollar.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import microcosm.fit
import numpy as np

_spec = importlib.util.spec_from_file_location(
    "split_excess", Path(__file__).with_name("split_excess.py")
)
cause = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cause
_spec.loader.exec_module(cause)
check, over = cause.check, cause.over

TOTAL = check.SCF_EDUCATION_DEBT_TOTAL_TARGET
GROUPS = tuple(check._attainment_groups())
#: The two parts of measure 1 without college in the log of run 51955534106.
OLD_PARTS = ("+0.57", "+2.15")
#: The three measures that missed their limits in the hold-out.
FAILED = ("1 no_college", "3 no_college", "2")


class GivenDebts:
    """Stands in for QRF: the first step looks the debts up, the second is real."""

    real = microcosm.fit.QRF
    debts = None
    looked_up = 0

    def __init__(self, **options):
        self.options = options

    def fit(self, table, *, targets, **options):
        if list(targets) == [TOTAL]:
            return self
        return type(self).real(**self.options).fit(table, targets=targets, **options)

    def predict(self, features, *, release_models):
        type(self).looked_up += len(features)
        return {TOTAL: type(self).debts.loc[features.index].to_numpy(dtype=float)}


def second_step_on(donor, debts, *, seed, name):
    """The arm "new" with ``debts`` in place of the first step's draws."""

    GivenDebts.debts, GivenDebts.looked_up = debts, 0
    microcosm.fit.QRF = GivenDebts
    try:
        drawn = check.draw_arm(
            donor, "new", seed=seed, folds=check.FOLDS, n_estimators=check.N_ESTIMATORS
        )
    finally:
        microcosm.fit.QRF = GivenDebts.real
    if GivenDebts.looked_up != len(donor) or not np.array_equal(
        drawn[TOTAL].to_numpy(dtype=float), np.round(debts.to_numpy(dtype=float))
    ):
        raise ValueError("the second step didn't get the given debts.")
    print(f"drawn: seed {seed}, {name}", flush=True)
    return drawn


def by_group(homes, loans):
    """Sums per home, one column for each of the four groups of education."""

    total = loans[TOTAL].to_numpy(dtype=float)
    names = ("people", "debt", "home_dollars", "own", "own_dollars", "holder_home")
    columns = {name: [] for name in names}
    for numbers in check._attainment_groups().values():
        rows = dict.fromkeys(names, 0.0)
        for who in ("reference", "partner"):
            person = np.isin(getattr(homes, f"{who}_class"), numbers).astype(float)
            own = getattr(homes, f"{who}_own")
            for name, value in (
                ("people", 1.0),
                ("debt", total > 0),
                ("home_dollars", total),
                ("own", own > 0),
                ("own_dollars", own),
                ("holder_home", (own > 0) * total),
            ):
                rows[name] = rows[name] + homes.weight * person * value
        for name, value in rows.items():
            columns[name].append(value)
    return {name: np.column_stack(value) for name, value in columns.items()}


def average(t):
    """Own dollars per holder against the average holder of all groups."""

    everybody = t["own_dollars"].sum(-1, keepdims=True) / t["own"].sum(
        -1, keepdims=True
    )
    return over(t["own_dollars"], t["own"]) / everybody


FACTORS = {
    "first step: lives in a home with debt": lambda t: over(t["debt"], t["people"]),
    "first step: that home's debt": lambda t: over(t["home_dollars"], t["debt"]),
    "has an own loan, of those in a home with debt": lambda t: over(
        t["own"], t["debt"]
    ),
    "HOLDERS: has an own loan, of all (measure 1)": lambda t: over(
        t["own"], t["people"]
    ),
    "DOLLARS: own dollars per holder": lambda t: over(t["own_dollars"], t["own"]),
    "  the same against the average holder": average,
    "  the debt of the holder's home": lambda t: over(t["holder_home"], t["own"]),
    "  the holder's part of it": lambda t: over(t["own_dollars"], t["holder_home"]),
}


def dollars_split(survey, new, *, holders_first):
    """The holders' and the dollars' part of each group's excess in measure 3."""

    def share(holders, dollars):
        product = holders * dollars
        return product / product.sum(-1, keepdims=True)

    h_survey, h_new = survey["own"], new["own"]
    d_survey, d_new = (over(t["own_dollars"], t["own"]) for t in (survey, new))
    start, end = share(h_survey, d_survey), share(h_new, d_new)
    if holders_first:
        middle = share(h_new, d_survey)
        return middle - start, end - middle
    middle = share(h_survey, d_new)
    return end - middle, middle - start


def hand_check():
    """Two groups, one holder each with 10; then 3 holders with 20 against 1 with 10."""

    survey = {"own": np.array([1.0, 1.0]), "own_dollars": np.array([10.0, 10.0])}
    new = {"own": np.array([3.0, 1.0]), "own_dollars": np.array([60.0, 10.0])}
    first = [p[0] for p in dollars_split(survey, new, holders_first=True)]
    last = [p[0] for p in dollars_split(survey, new, holders_first=False)]
    if not (
        np.allclose(first, [0.25, 6 / 7 - 0.75])
        and np.allclose(last, [6 / 7 - 2 / 3, 1 / 6])
    ):
        raise ValueError(f"the split of measure 3 is wrong: {first}, {last}")


def main() -> int:
    cause.hand_check()
    hand_check()
    print(f"module {check.education_debt.__file__}", flush=True)
    donor = check.load_donor()
    homes = check.survey_homes(donor, donor)
    survey = check.values(homes)
    survey_draws = check.family_draws(homes)
    se = survey_draws.std(ddof=1).to_dict()

    # The arm of the old logs, or nothing.
    drawn = {"drawn debts": list(cause.draws_of_new(donor))}
    placed = {
        "drawn debts": [
            check.survey_homes(donor, d, graduate_rule=True)
            for d in drawn["drawn debts"]
        ]
    }

    def mean_distances(arm):
        rows = [check.values(h) for h in placed[arm]]
        mean = {name: float(np.mean([v[name] for v in rows])) for name in survey}
        return check.distances(mean, survey, se)

    away = {"drawn debts": mean_distances("drawn debts")}
    print("\nThe arm of the old logs once more, now and then:")
    same = set(away["drawn debts"]) == set(cause.OLD_LOG)
    for name, old in cause.OLD_LOG.items():
        now = f"{away['drawn debts'][name]:+.2f}"
        same &= now == old
        print(f"  {name}: {now} ({old}) {'same' if now == old else 'DIFFERENT'}")
    if not same:
        print("Not the same draws: nothing is read.")
        return 1
    seed = check.SEEDS[0]
    again = second_step_on(
        donor,
        drawn["drawn debts"][0][TOTAL],
        seed=seed,
        name="control, given the first step's own draws",
    )
    first = drawn["drawn debts"][0]
    apart = np.abs(again.to_numpy(dtype=float) - first.to_numpy(dtype=float)).max()
    if list(again.columns) != list(first.columns) or not apart <= 1e-6:
        print("The control differs from the arm it repeats: nothing is read.")
        return 1
    print(f"  the control returns the same table: {again.equals(first)}", flush=True)

    drawn["own debts"] = [
        second_step_on(donor, donor[TOTAL], seed=seed, name="own debts")
        for seed in check.SEEDS
    ]
    placed["own debts"] = [
        check.survey_homes(donor, d, graduate_rule=True) for d in drawn["own debts"]
    ]
    away["own debts"] = mean_distances("own debts")
    arms = tuple(drawn)
    seeds = range(len(check.SEEDS))

    # Noise: the same 1,000 draws of whole families on every side.
    distance_draws = {
        arm: sum((check.family_draws(h) - survey_draws) for h in placed[arm])
        / len(seeds)
        / np.array([se[name] or np.nan for name in survey_draws.columns])
        for arm in arms
    }
    noise = {arm: distance_draws[arm].std(ddof=1) for arm in arms}
    gap_noise = (distance_draws[arms[0]] - distance_draws[arms[1]]).std(ddof=1)
    print(
        "\nQuestion 1. The nine measures against the survey in SE, each with its own "
        "standard\nerror over the families: with the first step's debts, with the "
        "survey's own debts\n(the second step alone), and the difference, which the "
        "first step adds."
    )
    for name in cause.OLD_LOG:
        old, own = (away[arm][name] for arm in arms)
        left = (
            f"; still there with own debts: {100 * own / old:.0f}%"
            if (name in FAILED)
            else ""
        )
        print(
            f"  {name}: drawn {old:+.2f} (+-{noise[arms[0]][name]:.2f}), "
            f"own {own:+.2f} (+-{noise[arms[1]][name]:.2f}), "
            f"first step {old - own:+.2f} (+-{gap_noise[name]:.2f}){left}"
        )
    for arm in arms:
        beyond = sum(
            abs(d) > 2 if name != "2" else d > 2 for name, d in away[arm].items()
        )
        print(f"  {arm}: {beyond} of 9 beyond the old limit of 2 (no verdict)")
    for k in seeds:
        value = check.distances(check.values(placed["own debts"][k]), survey, se)
        print(
            f"  own debts, seed {check.SEEDS[k]} alone: "
            + ", ".join(f"{name} {value[name]:+.2f}" for name in FAILED)
        )
    fallback = sum(int(d["holder_by_fallback"].sum()) for d in drawn["own debts"])
    loans = sum(int((d[TOTAL] > 0).sum()) for d in drawn["own debts"])
    print(f"  own debts, holder by fallback: {fallback} of {loans} loans")

    # Sums over homes, and the same in 1,000 draws of whole families.
    families, code = np.unique(homes.family, return_inverse=True)
    n = len(families)
    times = np.random.default_rng(1).multinomial(
        n, np.full(n, 1.0 / n), size=check.FAMILY_DRAWS
    )

    def summed(table):
        return (
            {name: v.sum(axis=0) for name, v in table.items()},
            {
                name: times
                @ np.column_stack(
                    [np.bincount(code, weights=column, minlength=n) for column in v.T]
                )
                for name, v in table.items()
            },
        )

    def seven(homes, loans):
        """People without college by kind of home, then the other three groups."""

        cells, groups = cause.count(homes, loans), by_group(homes, loans)
        here = cells["people"] > 0
        return {
            name: np.column_stack([here * groups[name][:, [0]], groups[name][:, 1:]])
            for name in ("own", "own_dollars")
        }

    def tables(function):
        return summed(function(homes, donor)), {
            arm: [
                summed(function(h, d))
                for h, d in zip(placed[arm], drawn[arm], strict=True)
            ]
            for arm in arms
        }

    # Measure 1 without college, by kind of home, as in the cause run.
    cells = cause.count(homes, donor)
    debt_families = [
        len(np.unique(homes.family[cells["debt"][:, list(row)].sum(1) > 0]))
        for row in cause.ROWS.values()
    ]
    few = [" few families" if count < cause.FEW else "" for count in debt_families]
    (sums, draws), new = tables(cause.count)
    unit = se["1 no_college"]
    part, spread = {}, {}
    for arm in arms:
        part[arm] = [
            np.mean([cause.split(sums, new[arm][k][0])[side] for k in seeds], 0) / unit
            for side in (0, 1)
        ]
        spread[arm] = [
            np.mean([cause.split(draws, new[arm][k][1])[side] for k in seeds], 0) / unit
            for side in (0, 1)
        ]
    now = tuple(f"{p.sum():+.2f}" for p in part["drawn debts"])
    if now != OLD_PARTS or np.abs(part["own debts"][0]).max() > 1e-12:
        print(f"The split of measure 1 isn't the old one: {now}. Nothing more is read.")
        return 1
    print(
        "\nMeasure 1 without college, split as in run 51955534106 (A +0.57, B +2.15 come "
        "out\nagain). B, has an own loan in a home with debt, in SE of measure 1:"
    )
    for (row, columns), mark in zip(cause.ROWS.items(), few, strict=True):
        columns = list(columns)
        text = [
            f"{arm} {part[arm][1][columns].sum():+.2f} "
            f"(+-{spread[arm][1][:, columns].sum(1).std(ddof=1):.2f})"
            for arm in arms
        ]
        print(f"  {row}: {', '.join(text)}{mark}")
    print(
        "  By itself, among people without college in a home with debt, in the SE of "
        "the\n  survey's own value: an own loan, a child's own loan there, Parent PLUS "
        "there."
    )
    for (row, columns), mark in zip(cause.ROWS.items(), few, strict=True):

        def value(table, top, columns=columns):
            joined = cause.pooled(table, columns)
            return over(joined[top], joined["debt"])[..., 0]

        for arm in arms:
            text = []
            for name in ("own", "child", "plus"):
                unit_here = value(draws, name).std(ddof=1)
                gap = np.mean([value(new[arm][k][0], name) for k in seeds]) - value(
                    sums, name
                )
                text.append(
                    f"{name} {gap / unit_here:+.2f}"
                    if unit_here > 0
                    else f"{name} none"
                )
            print(f"    {row}, {arm}: {', '.join(text)}{mark}")

    # Measure 3: holders and dollars.
    (sums, draws), new = tables(by_group)
    print(
        "\nQuestion 2. What measure 3 is made of, each factor by itself against the "
        "survey, in\nthe SE of the survey's own value, by education ("
        + ", ".join(GROUPS)
        + "):"
    )
    for name, factor in FACTORS.items():
        unit_here = factor(draws).std(axis=0, ddof=1)
        for arm in arms:
            gap = np.mean([factor(new[arm][k][0]) for k in seeds], 0) - factor(sums)
            wide = np.mean([factor(new[arm][k][1]) for k in seeds], 0) - factor(draws)
            text = [
                f"{g / u:+.2f} (+-{w / u:.2f})" if u > 0 else "none"
                for g, u, w in zip(
                    gap, unit_here, wide.std(axis=0, ddof=1), strict=True
                )
            ]
            print(f"  {name}, {arm}: {', '.join(text)}")

    units = np.array([se[f"3 {group}"] for group in GROUPS])
    print(
        "\nThe excess of measure 3 in its own SE, split into the holders' part and the "
        "dollars'\npart (they add up to it), with the holders changed first and with the "
        "dollars first:"
    )
    for arm in arms:
        for holders_first in (True, False):
            parts, wide = (
                [
                    np.mean(
                        [
                            dollars_split(
                                side_survey,
                                new[arm][k][where],
                                holders_first=holders_first,
                            )[side]
                            for k in seeds
                        ],
                        0,
                    )
                    / units
                    for side in (0, 1)
                ]
                for where, side_survey in enumerate((sums, draws))
            )
            for g, group in enumerate(GROUPS):
                whole = away[arm][f"3 {group}"]
                if not np.isclose(parts[0][g] + parts[1][g], whole):
                    raise ValueError("the parts of measure 3 don't add up.")
                share = (
                    f" = {100 * parts[0][g] / whole:.0f}% and "
                    f"{100 * parts[1][g] / whole:.0f}%"
                    if g == 0
                    else ""
                )
                print(
                    f"  {arm}, {'holders' if holders_first else 'dollars'} first, "
                    f"{group}: {whole:+.2f} = holders {parts[0][g]:+.2f} "
                    f"(+-{wide[0][:, g].std(ddof=1):.2f}), dollars {parts[1][g]:+.2f} "
                    f"(+-{wide[1][:, g].std(ddof=1):.2f}){share}"
                )

    (sums, draws), new = tables(seven)
    print(
        "\nMeasure 3 without college by kind of home, in its SE (they add up to it): "
        "whole,\nholders' and dollars' part (mean of the two orders):"
    )
    for arm in arms:
        parts, wide = (
            [
                np.mean(
                    [
                        dollars_split(
                            side_survey, new[arm][k][where], holders_first=order
                        )[side]
                        for k in seeds
                        for order in (True, False)
                    ],
                    0,
                )
                / units[0]
                for side in (0, 1)
            ]
            for where, side_survey in enumerate((sums, draws))
        )
        if not np.isclose(sum(p[:4].sum() for p in parts), away[arm]["3 no_college"]):
            raise ValueError("the cells of measure 3 don't add up.")
        for (row, columns), mark in zip(cause.ROWS.items(), few, strict=True):
            columns = list(columns)
            both = (wide[0] + wide[1])[:, columns].sum(1).std(ddof=1)
            print(
                f"  {arm}, {row}: "
                f"{parts[0][columns].sum() + parts[1][columns].sum():+.2f} "
                f"(+-{both:.2f}), holders {parts[0][columns].sum():+.2f}, "
                f"dollars {parts[1][columns].sum():+.2f}{mark}"
            )
    print("\nDone: a diagnosis, without a limit or a verdict.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
