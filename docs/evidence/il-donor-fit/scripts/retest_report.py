"""Print round two's tables from the committed results: ``outputs/retest-tables.md``."""

from __future__ import annotations

import json

import measures
import numpy as np
from report import CELLS, OUT, table

OURS = "†"
#: The plan's names for one figure and its topic say more than the figure
#: measures, and the plan is committed. The tables use these names instead.
CLEARER = {
    "People aged 65 or over living alone": "People aged 65 or over who are a "
    "one-person family",
    "Older people living alone": "Older people in one-person families",
}


def clear(name: str) -> str:
    return CLEARER.get(name, name)


def show(value: float, unit: str) -> str:
    return f"{value:.1f}%" if unit == "percent" else f"{value:.2f}"


def israel(row: dict) -> str:
    """The Israeli figure, marked when we divided two printed ones to get it."""

    ours = "" if row["derivation"].startswith("as printed") else OURS
    return show(row["value"], row["unit"]) + ours


def within(row: dict, value: float, marks: dict) -> bool:
    """Whether a value meets the plan's mark: the rule ``retest_fit.py`` applies."""

    gap = abs(value - row["value"])
    if row["unit"] == "percent":
        rule = marks["held_out_percent"]
        return gap <= min(rule["points"], rule["relative"] * row["value"])
    return gap <= marks["held_out_other"]["relative"] * row["value"]


def main() -> None:
    plan = json.loads((OUT / "retest-plan.json").read_text())
    draws = json.loads((OUT / "retest-fit.json").read_text())["draws"]
    limits = plan["thresholds"]
    count = len(plan["totals"])
    lines = ["<!-- Written by scripts/retest_report.py. -->", "", "## Limits", ""]
    rows = []
    for draw in draws:
        gates = draw["gates"]
        rows.append(
            [
                str(draw["seed"]),
                f"{draw['thinning']['source_households_kept']:,}",
                f"{gates['source_household_ess']:,.0f}",
                f"{gates['max_over_positive_median']:.2f}",
                f"{gates['fitted_totals_within_5_percent']} of {count}",
                f"{max(abs(r['relative_error']) for r in draw['totals']):.1%}",
                f"{draw['age_cells_within_2_percent']} of 36",
                "pass" if gates["passes"] else "**fail**",
            ]
        )
    lines += table(
        [
            "Draw",
            "Source households used",
            f"Effective (at least {limits['source_household_ess_min']:,})",
            f"Largest over median (at most {limits['max_over_positive_median_max']})",
            "Fitted totals within 5%",
            "Largest fitted error",
            "Age cells within 2%",
            "Limits",
        ],
        rows,
    )

    marks = plan["pass_marks"]
    printed = sum(israel(row)[-1] != OURS for row in plan["held_out"])
    lines += [
        "## Held-out totals",
        "",
        f"{OURS} Our division of two printed figures: "
        f"{len(plan['held_out']) - printed} of the {len(plan['held_out'])}. "
        f"The other {printed} are printed.",
        "",
    ]
    rows, topics, before, still = [], {}, 0, 0
    for at, row in enumerate(plan["held_out"]):
        got = [draw["held_out"][at] for draw in draws]
        assert {g["id"] for g in got} == {row["id"]}
        after = [g["fitted"] for g in got]
        assert all(g["passes"] == within(row, g["fitted"], marks) for g in got)
        passed = sum(g["passes"] for g in got)
        started = all(within(row, g["start"], marks) for g in got)
        before += started
        still += started and passed == len(draws)
        topics.setdefault(row["topic"], []).append(passed == len(draws))
        rows.append(
            [
                clear(row["name"]),
                israel(row),
                show(np.mean([g["start"] for g in got]), row["unit"]),
                show(np.mean(after), row["unit"]),
                f"{show(min(after), row['unit'])} to {show(max(after), row['unit'])}",
                "pass"
                if passed == len(draws)
                else f"**fail** ({passed} of {len(draws)} draws pass)"
                if passed
                else "**fail**",
                f"{np.mean([g['explained_by_fitted_totals'] for g in got]):.0%}",
            ]
        )
    lines += table(
        [
            "Total",
            "Israel",
            "Before the fit",
            "After, mean of draws",
            "After, range",
            "Mark",
            "Local link to fitted totals",
        ],
        rows,
    )
    passing = sum(sum(got) for got in topics.values())
    lines += [
        f"{passing} of {len(plan['held_out'])} pass in every draw. At the start "
        f"weights {before} do, and {still} of those still pass after the fit.",
        "",
        "## Topics",
        "",
        f"The plan's rule: {marks['topic']}",
        "",
        f"Topics that pass: {sum(all(got) for got in topics.values())} of "
        f"{len(topics)}.",
        "",
    ]
    lines += table(
        ["Topic", "Held-out totals that pass", "Result"],
        [
            [
                clear(name),
                f"{sum(got)} of {len(got)}",
                "pass" if all(got) else "**fail**",
            ]
            for name, got in topics.items()
        ],
    )

    fixed = json.loads((OUT / "family-fault.json").read_text())["round_two"]
    lines += [
        "## Before and after the family-type correction",
        "",
        "A review found a fault in how the code gave families a type, after "
        "every result was known. The plan, the pass marks and the ten seeds are "
        "unchanged. Means and draws that pass, of ten.",
        "",
    ]
    rows = []
    for row, moved in zip(plan["held_out"], fixed["held_out"], strict=True):
        assert row["id"] == moved["id"]
        old, new = moved["before"], moved["after"]
        rows.append(
            [
                clear(row["name"]),
                israel(row),
                show(old["mean"], row["unit"]),
                show(new["mean"], row["unit"]),
                str(old["draws_passing"]),
                str(new["draws_passing"]),
            ]
        )
    lines += table(
        [
            "Total",
            "Israel",
            "First version",
            "Corrected",
            "First version, draws that pass",
            "Corrected, draws that pass",
        ],
        rows,
    )

    after = json.loads((OUT / "retest-followup.json").read_text())
    implied = after["families_implied_by_the_poverty_report"]["value"]
    named = {row["id"]: row for row in plan["held_out"]}
    lines += [
        "## Follow-up on the family unit",
        "",
        "Run after the held-out results were known. It scores nothing.",
        "",
    ]
    rows = []
    for row in after["summary"]:
        count = row["id"] == "families"
        kind = named.get(row["id"], {"name": "Families, millions", "unit": "ratio"})
        scale = 1e-6 if count else 1
        joined = [draw["joined"][row["id"]] for draw in after["draws"]]
        rows.append(
            [
                clear(kind["name"]),
                show(scale * implied, "ratio") + OURS if count else israel(kind),
                show(scale * row["apart"]["mean"], kind["unit"]),
                show(scale * row["joined"]["mean"], kind["unit"]),
                f"{show(scale * row['joined']['lowest'], kind['unit'])} to "
                f"{show(scale * row['joined']['highest'], kind['unit'])}",
                "no mark"
                if count
                else f"{sum(within(kind, value, marks) for value in joined)} "
                f"of {len(joined)}",
            ]
        )
    lines += table(
        [
            "Total",
            "Israel",
            "Grown children apart (declared)",
            "Joined to parents",
            "Joined, range",
            "Joined, draws within the mark",
        ],
        rows,
    )

    lines += [
        "## Follow-up without the 2023 records",
        "",
        "Run after the held-out results were known. It scores nothing. The other "
        "records keep their saved weights, and nothing is fitted again.",
        "",
    ]
    scored = {row["id"]: at for at, row in enumerate(plan["held_out"])}
    rows = []
    for row in after["without_2023_records"]:
        kind = named[row["id"]]
        every = [draw["held_out"][scored[row["id"]]]["fitted"] for draw in draws]
        rows.append(
            [
                kind["name"],
                israel(kind),
                show(np.mean(every), kind["unit"]),
                show(row["mean"], kind["unit"]),
                f"{show(row['lowest'], kind['unit'])} to "
                f"{show(row['highest'], kind['unit'])}",
            ]
        )
    lines += table(
        ["Total", "Israel", "All records", "Without 2023", "Without 2023, range"], rows
    )

    lines += ["## Fitted totals, error after the fit", ""]
    rows = []
    for at, row in enumerate(plan["totals"]):
        errors = [draw["totals"][at]["relative_error"] for draw in draws]
        rows.append(
            [
                f"`{row['id']}`",
                f"{row['value']:,.0f}",
                f"{np.mean(errors):+.1%}",
                f"{min(errors):+.1%} to {max(errors):+.1%}",
            ]
        )
    lines += table(["Total", "Target", "Mean of draws", "Range"], rows)

    lines += ["## Families with wages, support across draws", ""]
    rows = []
    for at, cell in enumerate(draws[0]["families_by_children_and_wages"]):
        got = [draw["families_by_children_and_wages"][at] for draw in draws]
        least = min(g["effective_source_households"] for g in got)
        rows.append(
            [
                f"{cell['children']}: {CELLS[cell['cell']]}",
                f"{min(g['source_households'] for g in got):,}",
                f"{least:,.0f}",
                f"{np.mean([g['share_of_families'] for g in got]):.1%}",
                f"{np.mean([g['mean_parents_wages_nis_a_month'] for g in got]):,.0f}",
                "enough" if measures.enough(got, limits) else "too few",
            ]
        )
    lines += table(
        [
            "Children and cell",
            "Fewest source households",
            "Fewest effective",
            "Share of these families",
            "Mean parents' wages, NIS a month",
            "NZ cell limits",
        ],
        rows,
    )
    path = OUT / "retest-tables.md"
    path.write_text("\n".join(lines).rstrip() + "\n")
    print(path)


if __name__ == "__main__":
    main()
