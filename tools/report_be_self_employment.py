"""Check Belgium's income maps and repeat their controls on the finished weights.

Call self_employment_report on the person table with its source household IDs.
Both versions give verdicts only until all linked reports have been reviewed together.
"""

from __future__ import annotations

from functools import cache
from math import fsum

import numpy as np

from microcosm.build.tail_estimators import (
    grouped_pareto_mle,
    parse_grouped_pareto_declaration,
)
from microcosm.build.transport.receipt_contract import receipt_draw_key
from microcosm.frame.concepts import derive_take_up_draws
from microcosm.frame.transport import quantile_map
from tools import build_be_transport_graph as graph
from tools import generate_be_target_references as facts
from tools.report_be_jobs import SIDE_RANGE
from tools.report_be_work_income import (
    INTERNAL,
    SMALLEST_GROUP,
    VERDICTS_NOTICE,
    WITHHELD,
    check_mapped_income,
    one_per_person,
    self_employment_step,
    surveyed_people,
    within,
)

# Comparison prices only. Neither series enters the maps.
CPI = {
    2021: {
        "year": 2021,
        "unit": "Belgian CPI, 2013 = 100",
        "value": 112.26,
        "calculation": "Published annual index",
        "source": "FPS Social Security, Vade Mecum 2025, part VI, table 1.1. https://socialsecurity.belgium.be/sites/default/files/content/docs/fr/publications/vademecum/vademecum2025_fr.pdf#page=200",
    },
    2025: {
        "year": 2025,
        "unit": "Belgian CPI, 2013 = 100",
        "value": 135.2975,
        "calculation": "Arithmetic mean of the twelve monthly observations",
        "source": "Statbel. https://bestat.statbel.fgov.be/bestat/api/views/86e1630a-239b-4cb4-9fc6-17f9ab892eff/result/PDF",
    },
}
MEN, WOMEN = map(int, facts.SELF_STUDY_BY_SEX["mean_income_by_sex"])
CPI_GAP = (MEN - WOMEN) * CPI[2025]["value"] / CPI[2021]["value"]
EDGE_GAP = (MEN - WOMEN) * 1.1403
Y_PRICES = {"cpi": (8233, 4116.41), "class_edges": (EDGE_GAP, EDGE_GAP / 2)}
LOW_EDGE = float(facts.self_income_edges("main")[1][1])
ZERO = float(facts.SELF_ZERO_TOP)
MEANS = {"main": (34059.86, 0.01), "side": (4967.22, 0.02)}
CONTRIBUTIONS = 5245.1e6
STREAMS = tuple(f":y{i:02d}" for i in range(1, 21))


@cache
def _distribution(activity):
    """Rebuild the shares and the fitted tail from the reviewed class counts."""
    people = facts.SELF_PEOPLE[activity]
    counts = [
        float(int(people[name]) * (facts.band_weight(activity, name, part) or 1))
        for name, part in facts.SELF_BANDS[activity]
    ]
    document = facts.self_employment_bands_document()["activities"][activity]
    rows = document["map_bands"]["bands"]
    anchors, bracket, iterations = parse_grouped_pareto_declaration(
        document["tail"]["estimator"]
    )
    fit = grouped_pareto_mle(
        [
            (row["reference"], row["lower"], row["upper"], count)
            for row, count in zip(rows, counts, strict=True)
            if row["reference"] in anchors
        ],
        bracket=bracket,
        iterations=iterations,
    )
    bands = [
        {"lower": row["lower"], "upper": row["upper"], "share": count / fsum(counts)}
        for row, count in zip(rows, counts, strict=True)
    ]
    return bands, {"method": "pareto", "alpha": fit.alpha_float}


def _map(keys, weights, activity, group=None):
    bands, tail = _distribution(activity)
    return quantile_map(keys, weights, bands, interpolation=tail, group=group)


def class_checks(activity, keys, mapped, weights):
    """Check each raw band's share against this group's largest tied weight."""
    bands, _ = _distribution(activity)
    if not len(weights):
        return [None] * len(bands)
    total = fsum(weights)
    _, blocks = np.unique(keys, return_inverse=True)
    limit = np.bincount(blocks, weights=weights).max() / total
    position = (
        np.searchsorted([row["lower"] for row in bands], mapped, side="right") - 1
    )
    return [
        within(abs(fsum(weights[position == i]) / total - row["share"]), limit)
        for i, row in enumerate(bands)
    ]


def y_prices(gap):
    """Both comparisons must pass, including in controls."""
    tests = {
        name: within(abs(gap - target), limit)
        for name, (target, limit) in Y_PRICES.items()
    }
    return {**tests, "passed": all(tests.values())}


def _gaps(income, men, weights):
    """Men less women in euros and women less men in percentage points."""
    if not men.any() or men.all():
        return None, None

    def difference(values):
        return float(
            np.average(values[men], weights=weights[men])
            - np.average(values[~men], weights=weights[~men])
        )

    return difference(income), -100 * difference(income < LOW_EDGE)


def _sex_checks(gaps):
    y, low = gaps
    if y is None:
        return {"Y": None, "L": None}
    return {"Y": y_prices(y), "L": within(abs(low - 12.9), 6.45)}


def _comparison(rule, control):
    y, low = control
    closer = (
        None
        if y is None
        else {
            "Y": all(
                abs(rule[0] - target) < abs(y - target)
                for target, _ in Y_PRICES.values()
            ),
            "L": abs(rule[1] - 12.9) < abs(low - 12.9),
        }
    )
    return {**_sex_checks(control), "rule_closer": closer}


def _draw(seeds, suffix=""):
    return derive_take_up_draws(
        seeds, receipt_draw_key(graph.INCOME_STREAM + suffix, "0")
    )


def _controls(seeds, signed, men, weights):
    """Keep the people and weights fixed. Only the income order varies."""
    positive = signed > 0

    def gaps(key, groups=None):
        amounts = _map(key, weights, "main", groups)
        return _gaps(np.where(amounts <= ZERO, 0, amounts), men, weights)

    def compare(suffix):
        draws = _draw(seeds, suffix)
        draws[draws == 0] = graph.MINIMUM_DRAW
        order = np.where(positive, signed, draws)
        rule = gaps(order, positive.astype(int))
        result = {"rule": _sex_checks(rule), "random": _comparison(rule, gaps(draws))}
        if not suffix:
            # Dense ranks preserve ties, including equal positive sums.
            ranks = np.unique(order, return_inverse=True)[1] + 1
            for name, last in (
                ("nonpositive_below", positive),
                ("nonpositive_above", ~positive),
            ):
                result[name] = _comparison(rule, gaps(ranks + len(order) * last))
        return result

    return {"named": compare(""), "streams": {tag: compare(tag) for tag in STREAMS}}


def _orders(person, main, side, seeds):
    first, second = (
        person[name].to_numpy(dtype=np.int64) for name in graph.PROFIT_CENTS
    )
    offset = graph.SIDE_OFFSET
    if any(((part < -offset) | (part > offset)).any() for part in (first, second)):
        raise ValueError("A component cannot be ordered in exact cents.")
    signed = first + second
    if ((signed <= -offset) | (signed > offset)).any():
        raise ValueError("The side offset cannot preserve the order.")
    draw = _draw(seeds)
    expected = {
        graph.INCOME_DRAW: draw,
        graph.MAIN_COMPONENT: np.where(main, np.where(signed > 0, 1, 2), 0),
        graph.MAIN_ORDER: np.where(
            main,
            np.where(signed > 0, signed, np.where(draw == 0, graph.MINIMUM_DRAW, draw)),
            0,
        ),
        graph.SIDE_ORDER: np.where(side, signed + offset, 0),
    }
    for name, values in expected.items():
        if not np.array_equal(person[name], values):
            raise ValueError(f"{name} differs from the income order.")
    return signed


def self_employment_report(person, weights, *, state, internal=False):
    """Verify the finished table and return marks without disclosing model figures."""
    if state != graph.SELF_INCOME:
        raise ValueError("The income report needs the income state.")
    self_employment_step(person, state, graph.INCOME_COLUMNS)
    check_mapped_income(person)
    weights = one_per_person("Calibrated weights", weights, len(person))
    if (weights <= 0).any() or not person["person_id"].is_unique:
        raise ValueError("Each person needs one positive calibrated weight.")
    surveyed = surveyed_people(person)
    seeds = one_per_person("take_up_seed", person["take_up_seed"], len(person))
    main, side = (
        person[name].to_numpy(bool)
        for name in (graph.MAIN_WORK_FLAG, graph.SIDE_WORK_FLAG)
    )
    signed = _orders(person, main, side, seeds)
    loss = side & (signed < 0)
    side_count = fsum(weights[side])
    if (
        side_count
        and fsum(weights[loss]) / side_count > _distribution("side")[0][0]["share"]
    ):
        raise ValueError("Side losses exceed the zero band's capacity.")
    net = person[graph.NET_INCOME].to_numpy()
    component = person[graph.MAIN_COMPONENT].to_numpy()
    classes, means = {}, {}
    for activity, mask, key, column in (
        ("main", main, graph.MAIN_ORDER, graph.MAIN_MAP),
        ("side", side, graph.SIDE_ORDER, graph.SIDE_MAP),
    ):
        raw = one_per_person(column, person[column], len(person))
        order = person[key].to_numpy()
        groups = component if activity == "main" else None
        # The compiler multiplies counts by floating point split weights.
        # Here the split is a fraction until the final conversion.
        if not np.allclose(
            raw, _map(order, weights, activity, groups), rtol=1e-12, atol=0
        ):
            raise ValueError(f"The {activity} map differs from its weighted ranks.")
        if not np.array_equal(net[mask], np.where(raw[mask] <= ZERO, 0, raw[mask])):
            raise ValueError(f"The {activity} map decodes to another net income.")
        for name, group in (
            {"positive": component == 1, "other": component == 2}
            if activity == "main"
            else {"side": side}
        ).items():
            classes[name] = class_checks(
                activity, order[group], raw[group], weights[group]
            )
        target, limit = MEANS[activity]
        means[activity] = (
            within(
                abs(np.average(net[mask], weights=weights[mask]) / target - 1), limit
            )
            if mask.any()
            else None
        )
    sex = person["sex"].to_numpy()
    if not np.isin(sex[main], ["male", "female"]).all():
        raise ValueError("The main income comparison needs sex.")
    men = sex[main] == "male"
    marks = _sex_checks(_gaps(net[main], men, weights[main]))
    paid = fsum(weights * person[graph.SELF_EMPLOYED].to_numpy())
    contributions = within(abs(paid / CONTRIBUTIONS - 1), 0.086)
    ages = person["age"].to_numpy()
    surveyed_ages = (ages >= 15) & (ages <= 64)
    survey = fsum(weights[side & surveyed_ages])
    small_difference = any(
        0 < len(np.unique(surveyed[group])) < SMALLEST_GROUP
        for group in (side, ~side, side & surveyed_ages, side & ~surveyed_ages)
    )
    # No linked numeric output is cleared in isolation, even for large cells.
    return {
        "notice": INTERNAL if internal else VERDICTS_NOTICE,
        "state": state,
        "figures": WITHHELD,
        "targets_and_limits": {
            "side_people": SIDE_RANGE,
            "means_and_relative_limits": MEANS,
            "L_percentage_points": [12.9, 6.45],
            "L_below_eur": LOW_EDGE,
            "contributions_eur_and_relative_limit": [CONTRIBUTIONS, 0.086],
            "class_shares": "Each group's largest weight tied on one key divided by the group's total weight.",
        },
        "marks": {
            "side_people": SIDE_RANGE[0] <= side_count <= SIDE_RANGE[1],
            "classes": classes,
            "mean_main": means["main"],
            "mean_side": means["side"],
            "losses": True,
            "children": True,
            "tariffs": True,
            "contributions": contributions,
            **marks,
        },
        "stop": not (
            all(means.values()) and all(all(checks) for checks in classes.values())
        ),
        "controls": _controls(seeds[main], signed[main], men, weights[main])
        if main.any()
        else None,
        "prices": {
            "indices": CPI,
            "indexed_gap": CPI_GAP,
            "targets_and_limits": Y_PRICES,
        },
        "comparisons": {
            "Eurostat, second job at ages 15 to 64": {
                "published": SIDE_RANGE[0],
                "model": WITHHELD,
                "difference": WITHHELD,
                "at_least_published": WITHHELD
                if small_difference
                else survey >= SIDE_RANGE[0],
            },
            "INASTI, side activity": {"published": 350351, "model": WITHHELD},
            "INASTI, activity after pension age": {
                "published": 151946,
                "model": WITHHELD,
            },
        },
        "notes": [
            "The register includes helpers. Age alone cannot identify retirement status.",
            "The Planning Bureau measures net mixed income, which also includes returns on capital.",
            "The contribution forecast includes people abroad and all activity statuses.",
            "The US comparison on the new employee draw is about five times too high.",
            "Income by sex and totals of contributions and income tax are withheld pending joint review.",
        ],
    }
