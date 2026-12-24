"""Write round two's plan before any round-two fit: ``outputs/retest-plan.json``.

It keeps round one's published totals, fits all of them, adds the totals round
one left out, corrects the wage map with printed figures only, and declares
the held-out totals, the pass marks and the random draws. It reads no donor
record.

    python retest_plan.py --notes <folder with the two JSON files>
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import donor
from make_plan import WAGE_BANDS, Book, sha256
from scipy.optimize import brentq

from microcosm.build.tail_estimators import grouped_pareto_mle

OUT = donor.HERE.parent / "outputs"
YEAR = "2024"
SEEDS = list(range(1, 11))
#: Round one's totals that round two doesn't fit as such.
NOT_CARRIED = {
    "families.children.6+": "replaced by its two parts, 6 and 7 or more",
    "families.children_total": "follows from the fitted family counts",
    "median_wage.total": "now an input to the wage map",
    "median_wage.men": "follows closely from the fitted wage bands",
    "median_wage.women": "follows closely from the fitted wage bands",
    "workers.self_employed": "replaced by its two parts, by sex",
    "workers.all_workers": "replaced by its two parts, by sex",
}

POVERTY = {
    "publisher": "National Insurance Institute of Israel",
    "title": "Poverty and income inequality report 2024 (December 2025)",
    "url": "https://www.btl.gov.il/Publications/oni_report/Documents/dohahoni2024.pdf",
    "file_sha256": "d58df3f74351d6e5091e696c0d1f0d368646ab4b95403358dd9ac663b137b36e",
    "retrieved": "2026-12-23",
}
MOTHERS = {
    "publisher": "Central Bureau of Statistics, Israel",
    "title": "Labour Force Survey 2024, publication 1988, table 6.1",
    "url": "https://www.cbs.gov.il/he/publications/DocLib/2026/lfs24_1988/t06_01.pdf",
    "file_sha256": "ada953360c4d1adf2330b31ca61a5af11b52dde97b07c78ae4af958aa8140093",
    "retrieved": "2026-12-23",
}
HOMES = {
    "publisher": "Central Bureau of Statistics, Israel",
    "title": "Households: economic characteristics and housing density, based on "
    "the Labour Force Survey 2023, publication 1963, main findings",
    "url": "https://www.cbs.gov.il/he/publications/DocLib/2025/1963/intro_e.pdf",
    "file_sha256": "a73232b151aee5d7479295b1c92a6c7d3b5be4c9922a641009287c6385400071",
    "retrieved": "2026-12-23",
}
LONE = {
    "publisher": "Central Bureau of Statistics, Israel",
    "title": "Statistical Abstract of Israel 2025, no. 76, table 2.47",
    "url": "https://www.cbs.gov.il/he/publications/DocLib/2025/"
    "2.ShnatonPopulation/st02_47.xlsx",
    "file_sha256": "62d3c253e7320401b67f1954c7b1f34f807c8791888a2675f295323d36f7d22c",
    "retrieved": "2026-12-23",
}

BEARS = {
    "earners": "Partly. The fit fixes how many people work, by sex, and how many "
    "families of each type there are. It doesn't fix how earners combine in a "
    "family.",
    "income": "Partly. The fit fixes total wages by sex, not which families earn them.",
    "older": "Partly. The fit fixes people by age and sex, one-person households "
    "and couples without children, not living alone by age.",
    "mothers": "Partly. The fit fixes how many women had wages in the year. It "
    "doesn't use current employment or tie work to children.",
    "homes": "Partly. The fit fixes workers by sex and households by size. It "
    "doesn't use current employment or how earners combine in a household.",
    "lone": "Barely. The fit fixes the number of lone-parent families and people "
    "by age and sex, not who the lone parents are.",
    "lone_children": "Partly. The fit fixes families by number of children and "
    "lone-parent families, not the two together.",
}


def held_out() -> list[dict]:
    """Every held-out total, with the figures as printed."""

    rows: list[dict] = []

    def add(
        key, topic, name, value, unit, source, where, bears, note=None, printed=None
    ):
        rows.append(
            {
                "id": key,
                "topic": topic,
                "name": name,
                "value": value,
                "unit": unit,
                "period": "2023" if source is HOMES else YEAR,
                "derivation": note or "as printed",
                "printed": printed if printed is not None else value,
                "source": {**source, "location": where},
                "does_a_fitted_total_bear_on_it": BEARS[bears],
            }
        )

    topic = "Earners in the family"
    for key, name, value in (
        ("none", "No earner, head aged 25-64", 8.5),
        ("one", "One earner, head aged 25-64", 39.9),
        ("two_or_more", "Two or more earners, head aged 25-64", 51.6),
    ):
        add(
            f"earners.head_25_64.{key}",
            topic,
            name,
            value,
            "percent",
            POVERTY,
            "page 32, text and figure 12",
            "earners",
        )
    for key, name, value in (
        ("one", "One earner, all families", 38.7),
        ("two_or_more", "Two or more earners, all families", 39.3),
    ):
        add(
            f"earners.all.{key}",
            topic,
            name,
            value,
            "percent",
            POVERTY,
            "appendix table 6b, page 62",
            "earners",
        )

    topic = "Income by kind of family"
    where = "appendix table 1b, pages 56-57, economic income per family, 2024"
    for key, name, top, bottom in (
        (
            "four_or_more_over_one_to_three",
            "4 or more children, over 1 to 3 children",
            262529,
            350161,
        ),
        (
            "five_or_more_over_one_to_three",
            "5 or more children, over 1 to 3 children",
            221060,
            350161,
        ),
        (
            "lone_parent_over_with_children",
            "Lone parents, over all families with children",
            195417,
            334537,
        ),
        (
            "one_earner_over_two",
            "One earner, over two or more earners",
            163958,
            418099,
        ),
    ):
        add(
            f"income.{key}",
            topic,
            name,
            top / bottom,
            "ratio",
            POVERTY,
            where,
            "income",
            "our ratio of two printed averages. The published income is from "
            "work, occupational pensions and capital. The donor's is from work "
            "only, because we have no Israeli map for the rest",
            [top, bottom],
        )

    add(
        "older.alone",
        "Older people living alone",
        "People aged 65 or over living alone",
        38.2,
        "percent",
        POVERTY,
        "appendix table 14a, page 74",
        "older",
        "as printed. The report's family is a single person or a couple, with or "
        "without children, so an older person who lives with grown children may "
        "count as alone. The donor measure uses the same family",
    )

    topic = "Mothers' employment"
    for key, name, employed, women in (
        ("children.none", "Women with no child under 15", 1212.3, 2426.8),
        ("children.1", "Mothers of 1 child under 15", 272.9, 347.0),
        ("children.2", "Mothers of 2", 275.3, 344.0),
        ("children.3", "Mothers of 3", 181.3, 231.1),
        ("children.4+", "Mothers of 4 or more", 125.2, 172.5),
        ("youngest.0-1", "Mothers, youngest child 0-1", 206.6, 275.7),
        ("youngest.2-4", "Mothers, youngest child 2-4", 230.5, 299.6),
        ("youngest.5-9", "Mothers, youngest child 5-9", 232.6, 288.3),
        ("youngest.10-14", "Mothers, youngest child 10-14", 184.9, 231.0),
    ):
        add(
            f"employed_women.{key}",
            topic,
            name,
            100 * employed / women,
            "percent",
            MOTHERS,
            "table 6.1, block GRAND TOTAL, employed persons and total, thousands",
            "mothers",
            "our division of the printed employed women by the printed women",
            [employed, women],
        )

    topic = "Employment in the household"
    for key, name, value, where in (
        ("any", "Households with an employed person", 79.4, "page 16"),
        ("one", "One employed, of those", 41.0, "page 15"),
        ("two", "Two employed, of those", 43.2, "page 15"),
        ("three_or_more", "Three or more employed, of those", 15.7, "page 15"),
        (
            "with_children",
            "Households with children, with an employed person",
            95.5,
            "page 17",
        ),
        (
            "children_with_none",
            "Children in households with no employed person",
            5.2,
            "page 17",
        ),
        (
            "children_with_one",
            "Children with one employed person, of those with any",
            31.5,
            "page 17",
        ),
    ):
        add(
            f"employed_homes.{key}",
            topic,
            name,
            value,
            "percent",
            HOMES,
            where,
            "homes",
        )
    for key, name, value in (
        ("one", "Children per household, one employed person", 2.64),
        ("two", "Children per household, two employed persons", 2.51),
        ("three_or_more", "Children per household, three or more", 1.78),
    ):
        add(
            f"children_per_home.{key}",
            topic,
            name,
            value,
            "children",
            HOMES,
            "page 18, households with children",
            "homes",
        )

    topic = "Who lone parents are"
    where = "row GRAND TOTAL and the rows named, families with youngest child 0-17"
    for key, name, part, unit, bears in (
        ("women", "Lone parents who are women", 113.5, "percent", "lone"),
        ("under_35", "Lone parents aged up to 34", 19.3, "percent", "lone"),
        ("55_or_over", "Lone parents aged 55 or over", 10.2, "percent", "lone"),
        (
            "children",
            "Children under 18 per lone-parent family",
            240.6,
            "children",
            "lone_children",
        ),
    ):
        add(
            f"lone_parents.{key}",
            topic,
            name,
            (100 if unit == "percent" else 1) * part / 138.4,
            unit,
            LONE,
            where,
            bears,
            "our division of two printed counts, in thousands",
            [part, 138.4],
        )
    return rows


def corrected_map(rows: list[dict], mean: float, median: float) -> dict:
    """Band shapes that keep the printed shares, median and mean.

    The band that holds the median is cut there. Inside every band below the
    top one, a wage sits at ``lower + (upper - lower) * rank ** power``, where
    ``rank`` runs from 0 to 1. Round one had a power of 1. One power for all
    bands makes the mean equal the printed mean. The Pareto tail is unchanged.
    """

    total = sum(row["share_percent"] for row in rows)
    bands, below = [], 0.0
    for row in rows:
        share = row["share_percent"] / total
        cut = 12 * median
        if row["lower"] < cut and (row["upper"] is None or cut < row["upper"]):
            low = 0.5 - below
            bands.append({**row, "upper": cut, "share": low})
            bands.append({**row, "lower": cut, "share": share - low})
        else:
            bands.append({**row, "share": share})
        below += share
    tail = grouped_pareto_mle(
        [
            (row["band"], row["lower"], row["upper"], row["share_percent"])
            for row in rows[-3:]
        ],
        bracket=(Fraction("1.00000095367431640625"), Fraction(64)),
        iterations=64,
    ).alpha_float

    def means(power: float) -> list[float]:
        inside = [
            row["lower"] + (row["upper"] - row["lower"]) / (1 + power)
            for row in bands[:-1]
        ]
        return [*inside, bands[-1]["lower"] * tail / (tail - 1)]

    def gap(power: float) -> float:
        got = sum(
            row["share"] * value for row, value in zip(bands, means(power), strict=True)
        )
        return got - 12 * mean

    power = brentq(gap, 0.1, 50, xtol=1e-12)
    return {
        "bands_nis_a_year": [
            {
                "band": row["band"],
                "lower": row["lower"],
                "upper": row["upper"],
                "share": row["share"],
                "mean": value,
            }
            for row, value in zip(bands, means(power), strict=True)
        ],
        "power": power,
        "pareto_alpha": tail,
        "printed_mean_nis_a_month": mean,
        "printed_median_nis_a_month": median,
        # The name is misleading, and the plan is committed, so it stays. This
        # is the mean with even bands (power 1) AND round two's cut at the
        # median. Round one's own map had no such cut: ``explain.py`` gives its
        # implied mean and the mean its earners had.
        "round_one_mean_nis_a_month": (12 * mean + gap(1.0)) / 12,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notes", type=Path, required=True)
    args = parser.parse_args()
    demo = Book(args.notes / "demographic-totals.json")
    income = Book(args.notes / "income-totals.json")
    first = donor.load_plan()
    coverage = first["coverage_factor"]["value"]
    totals = [
        {**row, "role": "fit"}
        for row in first["totals"]
        if row["id"] not in NOT_CARRIED
    ]

    def add(key, family, value, unit, names, book, derivation):
        totals.append(
            {
                "id": key,
                "family": family,
                "role": "fit",
                "value": value,
                "unit": unit,
                "period": YEAR,
                "derivation": derivation,
                "sources": [book.source(book.records[name]) for name in names],
            }
        )

    for kind in ("couple", "lone_parent"):
        names = [
            f"fam_type.{YEAR}.total.{kind}_youngest_{age}"
            for age in ("18_24", "25plus")
        ]
        add(
            f"families.type.{kind}_youngest_18_plus",
            "families_type",
            round(1000 * sum(demo.records[n]["value"] for n in names) * coverage),
            "families",
            names,
            demo,
            "sum of the two printed counts, times the coverage factor",
        )
    for sex in ("men", "women"):
        for key, name in (
            ("self_employed", f"nii-self-emp-own-count-{sex}-{YEAR}"),
            ("all_workers", f"nii-all-workers-count-{sex}-{YEAR}"),
        ):
            add(
                f"workers.{key}.{sex}",
                "workers",
                income.records[name]["value"],
                "people",
                [name],
                income,
                "as printed, in single units",
            )

    def printed(key: str) -> float:
        return income.records[key]["value"]

    wages = corrected_map(
        first["wage_bands_nis_a_year"],
        printed(f"nii-employees-wage-mean-month-in-year-total-{YEAR}"),
        printed(f"nii-employees-wage-median-month-in-year-total-{YEAR}"),
    )
    by_band = {}
    for row in wages["bands_nis_a_year"]:
        held = by_band.setdefault(row["band"], [0.0, 0.0])
        held[0] += row["share"] * row["mean"]
        held[1] += row["share"]
    value = {row["id"]: row["value"] for row in totals}
    wages["wage_total_if_every_band_fits_over_printed"] = {
        sex: sum(
            value[f"employees.{sex}.{band}"] * got / share
            for band, (got, share) in by_band.items()
        )
        / value[f"wages.{sex}"]
        for sex in ("men", "women")
    }
    own_bands = [
        {
            **row,
            "share_percent": printed(
                f"nii-self-emp-own-share-month-in-year-{row['band']}-total-{YEAR}"
            ),
        }
        for row in first["wage_bands_nis_a_year"]
    ]
    own = corrected_map(
        own_bands,
        printed(f"nii-self-emp-own-mean-month-in-year-total-{YEAR}"),
        printed(f"nii-self-emp-own-median-month-in-year-total-{YEAR}"),
    )

    plan = {
        "written": "2026-12-23",
        "round": "two",
        "declared": "before any round-two fit and before any held-out measure "
        "below was computed on the donor",
        "seen_before_declaring": [
            "All of round one's results, its held-out errors included.",
            "Round one's support file: 7 or more children need 13.7 times "
            "their start weight.",
            "The donor's unweighted count of people aged 15 or over by current "
            "employment status, looked at to check that the column is filled in.",
            "Every published figure below.",
        ],
        "reference_year": YEAR,
        "coverage_factor": first["coverage_factor"],
        "wage_map": {
            **wages,
            "source": "National Insurance Institute, survey 326, tables 33 and 42",
            "change": "Round one spread wages evenly inside each band below the "
            "top one. Its mean ran above the printed mean. Round two bends every "
            "band by one power and passes through the printed median.",
        },
        "self_employment_map": {
            **own,
            "source": "National Insurance Institute, survey 326, tables 81 and 90",
            "use": "Family income in the held-out ratios only. No fitted total "
            "uses it. Losses count as zero.",
        },
        "donor": first["donor"],
        "settings": first["nz_settings"],
        "thresholds": first["thresholds"],
        "thinning": {
            "rule": "Keep every source household with a family of five or more "
            "children. Keep a random share of the others, so each class needs "
            "about the same weight.",
            "start_ratio_of_7_plus": 2.5,
            "why_it_differs_from_round_one": "Round one fitted 6 or more children "
            "as one total and set that class to need 2.5 times its start weight. "
            "Round two fits 7 or more on its own. At round one's rate that class "
            "would need about 4 times, above the cap of 3, so round two keeps "
            "fewer small families.",
            "seeds": SEEDS,
        },
        "pass_marks": {
            "fit": "In every draw: at least 4,000 effective source households, "
            "largest over median weight at most 5, every fitted total within 5%.",
            "held_out_percent": {
                "points": 3,
                "relative": 0.25,
                "rule": "Within 3 percentage points and within a quarter of the "
                "published figure, in every draw.",
            },
            "held_out_other": {
                "relative": 0.10,
                "rule": "Ratios and averages: within 10%, in every draw.",
            },
            "topic": "US records can stand in for a topic if every held-out total "
            "in it passes.",
            "status": "The held-out marks are our choice. New Zealand's checks "
            "have none of this kind.",
        },
        "not_fitted": {
            **NOT_CARRIED,
            "other families (20,200 printed)": "siblings alone, or grandparents "
            "with grandchildren. The family builder doesn't form them",
        },
        "sources_that_disagree": "The bureau's survey makes lone parents 11.2% of "
        "families with children under 18 (138.4 of 1,237.0 thousand). The poverty "
        "report's records make them 15.4% (5.5 of 35.8 percent of all families). "
        "Both shares are our division. We fit the bureau's count, as in round one.",
        "input_sha256": {
            "plan.json": sha256(donor.PLAN),
            "demographic-totals.json": sha256(args.notes / "demographic-totals.json"),
            "income-totals.json": sha256(args.notes / "income-totals.json"),
        },
        "totals": totals,
        "held_out": held_out(),
    }
    assert {row["band"] for row in wages["bands_nis_a_year"]} == {
        band for band, _, _ in WAGE_BANDS
    }
    path = OUT / "retest-plan.json"
    path.write_text(json.dumps(plan, indent=1, ensure_ascii=False) + "\n")
    print(path, len(totals), "fitted,", len(plan["held_out"]), "held out")
    print(json.dumps(plan["wage_map"], indent=1))
    print(json.dumps(plan["self_employment_map"], indent=1))


if __name__ == "__main__":
    main()
