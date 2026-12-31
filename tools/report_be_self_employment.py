"""Check Belgium's income maps and repeat their controls on the finished weights.

Call self_employment_report on the person table with its source household IDs.
Both versions give verdicts only until all linked reports have been reviewed together.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from math import fsum

import numpy as np
from pandas.api.types import infer_dtype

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
    CENT,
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
FIXED_ORDERS = ("random", "nonpositive_below", "nonpositive_above")
MAP_VARIANTS = {
    "even": "Spread each published closed class evenly, keeping its full count.",
    "tail_other": "Give main and side work each other's fitted Pareto exponent.",
    "tail_lower": "Use a Pareto exponent of 1.00000095, the lowest that the estimator may return. An extreme, not a plausible tail.",
    "tail_upper": "Use a Pareto exponent of 64, the highest that the estimator may return. An extreme, not a plausible tail.",
    "unknown_low": "Put all unknown incomes in the zero class.",
    "unknown_high": "Put all unknown incomes in the open class.",
}
RERUN_GRAPH = (
    "On the finished weights, vary be.self.order and be.self.map as in the income "
    "controls. For streams, suffix only be.self.draw's income stream. In a fixed or "
    "random order all main workers are one component, 1, and their key is the one that "
    "_income_order gives. Replay "
    "be.self.net, be.self.contribution, be.self.gross and all dependent rules "
    "including be.work.contribution_costs, the credit and final work tax, through "
    "be.income_tax.total when pension tax is on."
)

# What another income order or map can change, in each pension state. Who has side
# work, employee pay, tariffs, pensions, the unemployment draw and every answer stay.
# The pensioner tax stays too. Its rule names the credit's three incomes among its
# inputs, so a change there is refused by name and somebody looks: a run with other
# pension credits would show up in the same columns.
REPLAYED = frozenset(
    {
        *(set(graph.INCOME_COLUMNS) - {graph.SIDE_WORK_FLAG, graph.SIDE_ORDER}),
        graph.GROSS_INCOME,
        graph.HAS_PROFIT,
        graph.COSTS,
        graph.SELF_EMPLOYED,
        graph.CONTRIBUTION_BEFORE,
        "belgium_pit_article_289ter_activity_income",
        "belgium_pit_article_289ter_net_professional_income",
        "belgium_pit_article_289ter_total_net_income",
        graph.CREDIT,
        graph.CREDIT_INPUT,
        "belgium_pit_self_employment_reduced_state_tax_after_autonomy_factor",
        "belgium_pit_self_employment_regional_additional_tax",
        "belgium_pit_self_employment_local_additional_tax",
        graph.WORK_TAX,
        graph.TAX_BEFORE,
        graph.TAX_BEFORE_CREDIT,
        graph.TOTAL_TAX,
        graph.TOTAL_TAX_FILE,
    }
)


@cache
def _distribution(activity, variant=None):
    """Vary one assumption at a time. Keep the tail fit on the known counts."""
    if variant is not None and variant not in MAP_VARIANTS:
        raise ValueError("Unknown income map comparison.")
    people = facts.SELF_PEOPLE[activity]
    counts = []
    for name, part in facts.SELF_BANDS[activity]:
        share = facts.band_weight(activity, name, part) or 1
        if variant == "even" and part is not None:
            cut = facts.SELF_CUTS[activity, name][0]
            share = cut if part == "lower" else 1 - cut
        counts.append(float(int(people[name]) * share))
    document = graph.read(graph.SELF_BANDS_NAME)["activities"][activity]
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
    alpha = fit.alpha_float
    if variant in ("tail_lower", "tail_upper"):
        alpha = float(bracket[0 if variant == "tail_lower" else 1])
    if variant == "tail_other":
        alpha = _distribution("side" if activity == "main" else "main")[1]["alpha"]
    if variant in ("unknown_low", "unknown_high"):
        counts[0 if variant == "unknown_low" else -1] += int(people["unknown"])
    bands = [
        {"lower": row["lower"], "upper": row["upper"], "share": count / fsum(counts)}
        for row, count in zip(rows, counts, strict=True)
    ]
    return bands, {"method": "pareto", "alpha": alpha}


def _map(keys, weights, activity, group=None, *, variant=None):
    bands, tail = _distribution(activity, variant)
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


def _relative_to(value, reference):
    """Give direction only. No tolerance is defined for this comparison."""
    return "above" if value > reference else "below" if value < reference else "equal"


def _same(ours, theirs):
    """Same kind and same values. Nothing is cast, so 40.9 never passes as 40."""
    ours, theirs = (values.reset_index(drop=True) for values in (ours, theirs))
    gone = ours.isna().to_numpy()
    if not np.array_equal(gone, theirs.isna().to_numpy()):
        return False
    ours, theirs = ours[~gone], theirs[~gone]
    if not len(ours):
        return True
    # A file can hand back numbers or flags with gaps as Python objects. So this asks
    # the values for their kind. True and 1 differ, and so do 40 and 40.0.
    kind = infer_dtype(ours)
    if kind != infer_dtype(theirs):
        return False
    if kind.startswith("mixed") and list(map(type, ours)) != list(map(type, theirs)):
        return False
    return bool(np.all((ours == theirs).to_numpy(dtype=bool)))


def _check_taxes(rules):
    """The final tax follows from its parts, by the graph's own two rules."""

    def numbers(name):
        return one_per_person(name, rules[name], len(rules), signed=True)

    needed = [graph.WORK_TAX, graph.TAX_BEFORE_CREDIT, graph.CREDIT]
    total = graph.TOTAL_TAX in rules
    if total:
        needed += [
            graph.TOTAL_TAX_FILE,
            graph.PENSIONER_TAX,
            graph.RECEIVES_PENSION,
            graph.HAS_PROFIT,
        ]
    if missing := [name for name in needed if name not in rules]:
        raise ValueError(f"The tax check needs {missing}.")
    work = numbers(graph.WORK_TAX)
    before, credit = numbers(graph.TAX_BEFORE_CREDIT), numbers(graph.CREDIT)
    if (np.abs(before - credit - work) > CENT).any():
        raise ValueError(
            "The work tax isn't the tax before the credit less the credit."
        )
    if not total:
        return
    # self_employment_step has checked the profit flag against gross income.
    pensioner = numbers(graph.PENSIONER_TAX)
    receives, profit = (
        rules[name].to_numpy(bool)
        for name in (graph.RECEIVES_PENSION, graph.HAS_PROFIT)
    )
    takes = receives & (~profit | (pensioner >= work))
    if not np.array_equal(
        numbers(graph.TOTAL_TAX), np.where(takes, pensioner, work)
    ) or not np.array_equal(
        rules[graph.TOTAL_TAX_FILE].to_numpy(dtype=object), np.where(takes, "P", "S")
    ):
        raise ValueError("The total tax isn't the one that the graph takes.")


def _check_rerun(rules, person, fixed):
    """A rerun may change incomes and what the rules make of them, nothing else.

    ``fixed`` names what this kind of rerun may not change either.
    """
    if missing := sorted(set(person) - set(rules)):
        raise ValueError(f"A rerun lacks {missing}.")
    self_employment_step(rules, graph.SELF_INCOME, graph.INCOME_COLUMNS)
    check_mapped_income(rules)
    _check_taxes(rules)
    if changed := sorted(
        name
        for name in set(person) - (REPLAYED - fixed)
        if not _same(person[name], rules[name])
    ):
        raise ValueError(f"A rerun changed the people or their answers: {changed}.")
    # The rules look at one person at a time. So the same net income gives the same
    # contributions and tax, to the last digit.
    still = rules[graph.NET_INCOME].to_numpy() == person[graph.NET_INCOME].to_numpy()
    keys = {graph.INCOME_DRAW, graph.MAIN_COMPONENT, graph.MAIN_ORDER}
    maps = {graph.MAIN_MAP, graph.SIDE_MAP}
    if changed := sorted(
        name
        for name in (REPLAYED - keys - maps) & set(person)
        if not _same(person[name][still], rules[name][still])
    ):
        raise ValueError(f"A rerun changed {changed} at an unchanged net income.")


def _order_rerun(name, table, person, weights):
    """Return a rerun in the main run's row order, once its incomes fit its name."""
    ids = person["person_id"].to_numpy()
    rows = table.set_index("person_id", drop=False)
    if (
        not rows.index.is_unique
        or len(rows) != len(ids)
        or not rows.index.isin(ids).all()
    ):
        raise ValueError("The reruns must have the same people as the main order.")
    rows = rows.loc[ids].reset_index(drop=True)
    _check_rerun(rows, person, {graph.SIDE_MAP})
    main = person[graph.MAIN_WORK_FLAG].to_numpy(bool)
    signed = sum(person[column].to_numpy(np.int64) for column in graph.PROFIT_CENTS)
    seeds = one_per_person("take_up_seed", person["take_up_seed"], len(person))
    raw, keys = np.zeros(len(person)), np.zeros(len(person))
    component = np.zeros(len(person), dtype=int)
    if main.any():
        order, groups = _income_order(name, seeds[main], signed[main])
        raw[main] = _map(order, weights[main], "main", groups)
        # The build's rule numbers its groups 1 (positive) and 0. The graph writes 2.
        keys[main] = order
        component[main] = 1 if groups is None else np.where(groups == 1, 1, 2)
    stream = name.partition(":")[2]
    for column, values in (
        (graph.INCOME_DRAW, _draw(seeds, stream and ":" + stream)),
        (graph.MAIN_ORDER, keys),
        (graph.MAIN_COMPONENT, component),
    ):
        if not np.array_equal(rows[column].to_numpy(), values):
            raise ValueError(f"The rerun {name!r} holds another order's {column}.")
    mapped = one_per_person(graph.MAIN_MAP, rows[graph.MAIN_MAP], len(person))
    if not np.allclose(mapped[main], raw[main], rtol=1e-12, atol=0):
        raise ValueError(f"The rerun {name!r} holds another order's incomes.")
    net = np.where(mapped <= ZERO, 0, mapped)
    if not np.array_equal(rows[graph.NET_INCOME].to_numpy()[main], net[main]):
        raise ValueError(f"The rerun {name!r} decodes to another net income.")
    if not np.array_equal(
        rows[graph.NET_INCOME].to_numpy()[~main],
        person[graph.NET_INCOME].to_numpy()[~main],
    ):
        raise ValueError(f"The rerun {name!r} changed side income.")
    return rows


def _contributions(table, weights):
    return fsum(
        weights
        * one_per_person(graph.SELF_EMPLOYED, table[graph.SELF_EMPLOYED], len(table))
    )


def _fits_forecast(paid):
    return within(abs(paid / CONTRIBUTIONS - 1), 0.086)


def income_order_comparisons(person, weights, reruns):
    """Compare final rule tables from RERUN_GRAPH with the main order.

    Supply a mapping or an iterable of (name, person table) pairs, so only one
    rerun need be in memory. Use FIXED_ORDERS and STREAMS for the three fixed
    alternatives and 20 repeated rules. The repeated random controls can also
    be supplied as 'random:y01' through 'random:y20'. Contributions are the
    actual personal charges on main and side activity, as in the main mark.
    Each table's main incomes are made again from its name. A table under
    another run's name is refused.
    """
    if not person["person_id"].is_unique or person["person_id"].isna().any():
        raise ValueError("Each person needs a unique ID.")
    weights = one_per_person("Calibrated weights", weights, len(person))
    if not len(person) or (weights <= 0).any():
        raise ValueError("Each person needs one positive calibrated weight.")
    tax = graph.TOTAL_TAX if graph.TOTAL_TAX in person else graph.WORK_TAX
    _check_taxes(person)

    def totals(table):
        taxes = one_per_person(tax, table[tax], len(table), signed=True)
        return _contributions(table, weights), fsum(weights * taxes)

    named_paid, named_tax = totals(person)
    required = {*FIXED_ORDERS, *STREAMS}
    optional = {"random" + tag for tag in STREAMS}
    results = {}
    for name, table in reruns.items() if isinstance(reruns, Mapping) else reruns:
        if name in results or name not in required | optional:
            raise ValueError("Unexpected or repeated income order.")
        if (graph.TOTAL_TAX in table) != (tax == graph.TOTAL_TAX):
            raise ValueError("The runs must use the same final tax column.")
        paid, taxed = totals(_order_rerun(name, table, person, weights))
        results[name] = {
            "status": "reported",
            "contributions": _relative_to(paid, named_paid),
            # The main mark's own limit, read for this order. It stops nothing.
            "contributions_fit_forecast": _fits_forecast(paid),
            "income_tax": _relative_to(taxed, named_tax),
        }
    if required - results.keys() or (
        optional & results.keys() and optional - results.keys()
    ):
        raise ValueError("Missing income order reruns.")
    return results


def _component_means(component, net, weights):
    """Read each group's mean at the limit of all main workers together.

    The design (section 7) sets no limit for one group, so this stops nothing.
    """
    result = {}
    for name, group in (("positive", component == 1), ("other", component == 2)):
        if not group.any():
            result[name] = None
            continue
        mean = np.average(net[group], weights=weights[group])
        result[name] = {
            "status": "reported",
            "relative_to_main_aim": _relative_to(mean, MEANS["main"][0]),
            "within_main_limit": within(
                abs(mean / MEANS["main"][0] - 1), MEANS["main"][1]
            ),
        }
    return result


def y_prices(gap):
    """Both comparisons must pass, including in controls.

    Give one verdict. Two would place the withheld gap in a narrow range whenever
    they differ.
    """
    return all(within(abs(gap - target), limit) for target, limit in Y_PRICES.values())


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


def _income_order(name, seeds, signed):
    """Give the main workers' keys and groups in one order.

    The name is "" for the build's own order, a stream, a fixed order, or
    "random" with a stream. Only the build's rule has two groups.
    """
    kind, _, stream = name.partition(":")
    draws = _draw(seeds, stream and ":" + stream)
    draws[draws == 0] = graph.MINIMUM_DRAW
    if kind == "random":
        return draws, None
    positive = signed > 0
    order = np.where(positive, signed, draws)
    if not kind:
        return order, positive.astype(int)
    # Dense ranks preserve ties, including equal positive sums.
    ranks = np.unique(order, return_inverse=True)[1] + 1
    last = {"nonpositive_below": positive, "nonpositive_above": ~positive}[kind]
    return ranks + len(order) * last, None


def _controls(seeds, signed, men, weights, *, variant=None):
    """Keep the people and weights fixed. Only the income order varies."""

    def gaps(name):
        order, groups = _income_order(name, seeds, signed)
        amounts = _map(order, weights, "main", groups, variant=variant)
        return _gaps(np.where(amounts <= ZERO, 0, amounts), men, weights)

    def compare(stream):
        rule = gaps(stream)
        fixed = ("random" + stream,) if stream else FIXED_ORDERS
        return {
            "rule": _sex_checks(rule),
            **{name.partition(":")[0]: _comparison(rule, gaps(name)) for name in fixed},
        }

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


def _map_checks(person, weights, signed, seeds, *, variant=None, rules=None):
    """Score each map against the original targets, including the original splits."""
    main, side = (
        person[name].to_numpy(bool)
        for name in (graph.MAIN_WORK_FLAG, graph.SIDE_WORK_FLAG)
    )
    loss = side & (signed < 0)
    side_count = fsum(weights[side])
    capacity = _distribution("side", variant)[0][0]["share"]
    fits = not side_count or fsum(weights[loss]) / side_count <= capacity
    if not fits and variant is None:
        raise ValueError("Side losses exceed the zero band's capacity.")
    net = np.zeros(len(person))
    component = person[graph.MAIN_COMPONENT].to_numpy()
    classes, means, mean_checks = {}, {}, {}
    for activity, mask, key, column in (
        ("main", main, graph.MAIN_ORDER, graph.MAIN_MAP),
        ("side", side, graph.SIDE_ORDER, graph.SIDE_MAP),
    ):
        order = person[key].to_numpy()
        groups = component if activity == "main" else None
        raw = _map(order, weights, activity, groups, variant=variant)
        if rules is not None:
            actual = one_per_person(column, rules[column], len(person))
            # The compiler multiplies counts by floating point split weights.
            # Here the split is a fraction until the final conversion.
            if not np.allclose(actual, raw, rtol=1e-12, atol=0):
                raise ValueError(f"The {activity} map differs from its weighted ranks.")
            raw = actual
        net[mask] = np.where(raw[mask] <= ZERO, 0, raw[mask])
        for name, group in (
            {"positive": component == 1, "other": component == 2}
            if activity == "main"
            else {"side": side}
        ).items():
            classes[name] = class_checks(
                activity, order[group], raw[group], weights[group]
            )
        target, limit = MEANS[activity]
        mean = np.average(net[mask], weights=weights[mask]) if mask.any() else None
        means[activity] = mean
        mean_checks[activity] = (
            within(abs(mean / target - 1), limit) if mean is not None else None
        )
    contributions = None
    if rules is not None:
        if not np.array_equal(rules[graph.NET_INCOME], net):
            raise ValueError("The map decodes to another net income.")
        contributions = _fits_forecast(_contributions(rules, weights))
    losses = fits and not net[loss].any()
    sex = person["sex"].to_numpy()
    if not np.isin(sex[main], ["male", "female"]).all():
        raise ValueError("The main income comparison needs sex.")
    men = sex[main] == "male"
    return {
        "marks": {
            "side_people": SIDE_RANGE[0] <= side_count <= SIDE_RANGE[1],
            "classes": classes,
            "mean_main_by_component": _component_means(component, net, weights),
            "mean_main": mean_checks["main"],
            "mean_side": mean_checks["side"],
            "losses": losses,
            "children": True,
            "tariffs": True if rules is not None else None,
            "contributions": contributions,
            **_sex_checks(_gaps(net[main], men, weights[main])),
        },
        "stop": not (
            losses
            and all(mean_checks.values())
            and all(all(checks) for checks in classes.values())
        ),
        "controls": _controls(
            seeds[main], signed[main], men, weights[main], variant=variant
        )
        if main.any()
        else None,
    }, means


def _map_comparisons(person, weights, signed, seeds, baseline, map_reruns):
    if map_reruns.keys() - MAP_VARIANTS.keys():
        raise ValueError("Unknown income map rerun.")
    comparisons = {}
    for variant, description in MAP_VARIANTS.items():
        rules = map_reruns.get(variant)
        if rules is not None:
            _check_rerun(
                rules,
                person,
                {graph.INCOME_DRAW, graph.MAIN_COMPONENT, graph.MAIN_ORDER},
            )
        result, means = _map_checks(
            person, weights, signed, seeds, variant=variant, rules=rules
        )
        # Only the build's own map can stop it. A comparison misses by design.
        del result["stop"]
        comparisons[variant] = {
            "assumption": description,
            "status": "reported",
            "means_relative_to_named": {
                k: _relative_to(mean, baseline[k]) if mean is not None else None
                for k, mean in means.items()
            },
            **result,
        }
        if rules is None:
            comparisons[variant]["rules"] = (
                "Tariffs, actual contributions and the contribution part of the loss check "
                "need a rerun from be.self.net through the contribution and tax rules."
            )
    return comparisons


def self_employment_report(
    person, weights, *, state, internal=False, reruns=None, map_reruns=None
):
    """Verify the finished table and return marks without disclosing model figures.

    See income_order_comparisons for reruns. Optional map_reruns maps MAP_VARIANTS
    names to final person tables in the original row order, after varying only
    be.self.map and be.self.side_map and replaying their dependent rules.
    """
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
    named, means = _map_checks(person, weights, signed, seeds, rules=person)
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
        **named,
        "map_comparisons": _map_comparisons(
            person, weights, signed, seeds, means, map_reruns or {}
        ),
        "order_totals": income_order_comparisons(person, weights, reruns)
        if reruns is not None
        else {"status": "reruns required", "graph": RERUN_GRAPH},
        "prices": {
            "indices": CPI,
            "indexed_gap": CPI_GAP,
            "targets_and_limits": Y_PRICES,
        },
        "comparisons": {
            "Eurostat, second job at ages 15 to 64": {
                "status": "reported",
                "published": SIDE_RANGE[0],
                "model": WITHHELD,
                "difference": WITHHELD,
                "at_least_published": WITHHELD
                if small_difference
                else survey >= SIDE_RANGE[0],
            },
            "side_people_by_age": {
                "status": "missing reference",
                "missing": (
                    "No packaged counts by age group for Belgian employees with a "
                    "self-employed second job in 2025 (Eurostat lfsa_e2gps). "
                    "Only the combined ages 15 to 64 have a survey comparison."
                ),
            },
            "INASTI, side activity": {"published": 350351, "model": WITHHELD},
            "INASTI, activity after pension age": {
                "published": 151946,
                "model": WITHHELD,
            },
        },
        "notes": [
            "Survey counts of main self-employment are inputs to the work draw. The administrative fit is unchanged.",
            "Who has side work rests on US records. A Belgian employee needs a nonzero signed farm or nonfarm component, even if the two cancel.",
            f"The map assumes real incomes have stayed unchanged since {facts.SELF_INCOME_YEAR}. Only prices change.",
            f"The shape inside the bands comes from the older actuarial study of {facts.SELF_STUDY_YEAR} incomes.",
            "Unknown incomes are assumed to follow the same distribution as known incomes in each activity.",
            "The published classes count losses as zero. Every signed side loss must map to zero.",
            "The upper tails are estimated separately for main and side work from the last two published classes.",
            "The order makes no claim about individual ranks or the workers in mark D self.",
            "The register includes helpers. Age alone cannot identify retirement status.",
            "The Planning Bureau measures net mixed income, which also includes returns on capital.",
            "The contribution forecast includes people abroad and all activity statuses.",
            "The US comparison on the new employee draw is about five times too high.",
            "Both reports withhold pay, self-employment income, contributions and income tax by sex, household income distributions, gains or losses by income and family comparisons based on earnings order.",
            "Totals of contributions and income tax are withheld pending joint review.",
        ],
    }
