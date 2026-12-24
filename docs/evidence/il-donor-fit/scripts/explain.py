"""Measure the causes the README gives for the first round's misses.

It reads the cached donor and the saved weights of the first-round fits and
writes ``outputs/explanations.json``: likely repeat interviews among large
families, the share of large families in the donor and in Israel, the weight
ratio without them, and a decomposition of the held-out wage bands' errors
that holds fixed the band means of one fit. It runs no fit.

    python explain.py --cache <folder outside the repository>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import donor
import measures
import numpy as np

HELD_OUT_BAND = {"men": "75pct-to-100pct-avg", "women": "2-to-3x-avg"}
TOP_CODED_AGE = 80


def same_home(one: tuple, other: tuple, shift: int) -> bool:
    """Whether two homes match by sex and by ages 0 to 2 years on.

    The donor top-codes age, so two people of 80 or over always match. Ages
    are compared in order within each sex, which finds a match if one exists.
    """

    for sex in (False, True):
        a = np.sort(one[0][one[1] == sex])
        b = np.sort(other[0][other[1] == sex])
        if len(a) != len(b):
            return False
        gap = shift * (b - a)
        old = (a >= TOP_CODED_AGE) & (b >= TOP_CODED_AGE)
        if not (((gap >= 0) & (gap <= 2)) | old).all():
            return False
    return True


def matches(homes: dict, years: dict, shift: int) -> int:
    """Pairs of homes in consecutive survey years; each home is used once."""

    found = 0
    for year in sorted(set(years.values())):
        later = [k for k in homes if years[k] == year + 1]
        used: set[int] = set()
        for first in (k for k in homes if years[k] == year):
            for second in later:
                if second not in used and same_home(homes[first], homes[second], shift):
                    used.add(second)
                    found += 1
                    break
    return found


def repeats(data: dict) -> list[dict]:
    source, count = data["hh_source"], len(data["hh_source"])
    first = np.full(source.max() + 1, -1)
    backwards = np.arange(count)[::-1]
    first[source[backwards]] = backwards
    year = np.zeros(count, dtype=int)
    year[data["p_hh"]] = data["p_year"]
    largest = np.zeros(count, dtype=int)
    np.maximum.at(largest, data["u_hh"], data["u_children"])
    order = np.argsort(data["p_hh"], kind="stable")
    edge = np.searchsorted(data["p_hh"][order], np.arange(count + 1))
    rows = []
    for label, low, high in (("5", 5, 5), ("6+", 6, 99), ("7+", 7, 99)):
        chosen = [int(h) for h in first if low <= largest[h] <= high]
        homes = {
            h: (
                data["p_age"][order[edge[h] : edge[h + 1]]],
                data["p_female"][order[edge[h] : edge[h + 1]]],
            )
            for h in chosen
        }
        years = {h: int(year[h]) for h in chosen}
        pairs = matches(homes, years, 1)
        rows.append(
            {
                "children": label,
                "source_households": len(chosen),
                "likely_repeat_interviews": pairs,
                "distinct_households_estimate": len(chosen) - pairs,
                "matches_with_ages_going_down": matches(homes, years, -1),
            }
        )
    return rows


def implied_mean(rows: list[dict], alpha: float) -> float:
    """The monthly mean of round one's map: even inside a band, then Pareto."""

    whole = sum(row["share_percent"] for row in rows)
    means = [(row["lower"] + row["upper"]) / 2 for row in rows[:-1]]
    means.append(rows[-1]["lower"] * alpha / (alpha - 1))
    return (
        sum(row["share_percent"] * m for row, m in zip(rows, means, strict=True))
        / whole
        / 12
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    plan = donor.load_plan()
    value = {row["id"]: row["value"] for row in plan["totals"]}
    data = donor.load_cache(args.cache)
    start = donor.design_weights(
        data, 1000 * plan["coverage_factor"]["inputs_thousands"][0]
    )
    wage, receipt = donor.map_wages(data, start, plan)
    source = data["hh_source"]
    saved = donor.verify_cache(args.cache, "weights-no_cap.npz")
    with np.load(saved) as stored:
        fitted = stored["weights"]

    largest = np.zeros(source.max() + 1, dtype=int)
    np.maximum.at(largest, source[data["u_hh"]], data["u_children"])
    merged = measures.aggregate_source_weights(fitted, source)
    first_seen = np.unique(source, return_index=True)[1]
    classes = largest[source[np.sort(first_seen)]]
    median = np.median(merged)
    ratio = {
        "all": merged.max() / median,
        "without_6_or_more_children": merged[classes < 6].max() / median,
        "fewer_than_5_children": merged[classes < 5].max() / median,
        "source_households_above_5_medians": int((merged > 5 * median).sum()),
        "of_which_fewer_than_5_children": int(
            ((merged > 5 * median) & (classes < 5)).sum()
        ),
    }

    families = start[data["u_hh"]]
    with_children = data["u_children"] > 0
    six = data["u_children"] >= 6
    published_families = sum(
        value[f"families.children.{n}"] for n in ("1", "2", "3", "4", "5", "6+")
    )
    share = {
        "donor_at_start_percent": 100
        * families[six].sum()
        / families[with_children].sum(),
        "israel_2024_percent": 100 * value["families.children.6+"] / published_families,
        "note": "Families with six or more children as a share of families "
        "with children. The Israeli share is ours, from the printed counts.",
    }

    weight, bands = fitted[data["p_hh"]], {}
    for sex, is_sex in (("men", ~data["p_female"]), ("women", data["p_female"])):
        implied = needed = 0.0
        held = HELD_OUT_BAND[sex]
        for row in plan["wage_bands_nis_a_year"]:
            upper = np.inf if row["upper"] is None else row["upper"]
            mask = is_sex & (wage > row["lower"]) & (wage <= upper)
            mean = np.average(wage[mask], weights=weight[mask])
            count = value[f"employees.{sex}.{row['band']}"]
            implied += mean * count
            if row["band"] == held:
                held_mean, held_count = mean, count
                got = weight[mask].sum()
            else:
                needed += mean * count
        total = value[f"wages.{sex}"]
        bands[sex] = {
            "held_out_band": held,
            "error_if_the_other_bands_fit_at_these_means": (total - needed)
            / held_mean
            / held_count
            - 1,
            "error_in_the_no_cap_fit": got / held_count - 1,
            "wage_total_if_every_band_fits": implied / total - 1,
        }

    out = {
        "written": plan["written"],
        "plan_sha256": hashlib.sha256(donor.PLAN.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "donor_sha256": plan["donor"]["sha256"],
        "repeat_interviews": {
            "rule": "Two source households in consecutive survey years count as "
            "one if they have the same number of men and of women and each "
            "person is 0 to 2 years older. It misses households whose members "
            "changed.",
            "rows": repeats(data),
        },
        "large_families": share,
        "no_cap_weight_over_median": ratio,
        "wage_map": {
            "mean_at_start_nis_a_month": receipt["mean_nis_a_month"],
            "mean_the_map_implies_nis_a_month": implied_mean(
                plan["wage_bands_nis_a_year"], receipt["pareto_alpha"]
            ),
            "implied_mean_note": "Each band's printed share times its midpoint, "
            "with the fitted Pareto tail's mean for the open band. The mean at "
            "start is what the file's earners gave.",
            "published_mean_nis_a_month": 12511,
            "published_source": "National Insurance Institute, survey 326, table 33",
        },
        "held_out_wage_bands": {
            "note": "A conditional decomposition, not a test of cause. It takes "
            "every band's mean wage from the finished no_cap fit, the held-out "
            "band's included, sets the other bands to their published counts, "
            "and solves the wage total for the held-out band. Other weights "
            "would give other means.",
            **bands,
        },
    }
    path = donor.HERE.parent / "outputs" / "explanations.json"
    path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
