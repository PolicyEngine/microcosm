"""Print round two's tables from the committed results: ``outputs/retest-tables.md``."""

from __future__ import annotations

import json

import numpy as np
from report import CELLS, OUT, table


def show(value: float, unit: str) -> str:
    return f"{value:.1f}%" if unit == "percent" else f"{value:.2f}"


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

    lines += ["## Held-out totals", ""]
    rows, topics = [], {}
    for at, row in enumerate(plan["held_out"]):
        got = [draw["held_out"][at] for draw in draws]
        assert {g["id"] for g in got} == {row["id"]}
        after = [g["fitted"] for g in got]
        passed = sum(g["passes"] for g in got)
        topics.setdefault(row["topic"], []).append(passed == len(draws))
        rows.append(
            [
                row["name"],
                show(row["value"], row["unit"]),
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
            "Published",
            "Before the fit",
            "After, mean of draws",
            "After, range",
            "Mark",
            "Pinned by fitted totals",
        ],
        rows,
    )
    lines += ["## Topics", ""]
    lines += table(
        ["Topic", "Held-out totals that pass", "Result"],
        [
            [name, f"{sum(got)} of {len(got)}", "pass" if all(got) else "**fail**"]
            for name, got in topics.items()
        ],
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
        kind = named.get(row["id"], {"name": "Families, millions", "unit": "ratio"})
        scale = 1e-6 if row["id"] == "families" else 1
        value = implied if row["id"] == "families" else row["published"]
        rows.append(
            [
                kind["name"],
                show(scale * value, kind["unit"])
                + (" (implied)" if row["id"] == "families" else ""),
                show(scale * row["apart"]["mean"], kind["unit"]),
                show(scale * row["joined"]["mean"], kind["unit"]),
                f"{show(scale * row['joined']['lowest'], kind['unit'])} to "
                f"{show(scale * row['joined']['highest'], kind['unit'])}",
            ]
        )
    lines += table(
        [
            "Total",
            "Published",
            "Grown children apart (declared)",
            "Joined to parents",
            "Joined, range",
        ],
        rows,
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
        largest = max(g["largest_source_share"] or 0 for g in got)
        enough = (
            least >= limits["cell_ess_min"]
            and largest <= limits["cell_single_donor_share_max"]
        )
        rows.append(
            [
                f"{cell['children']}: {CELLS[cell['cell']]}",
                f"{min(g['source_households'] for g in got):,}",
                f"{least:,.0f}",
                f"{np.mean([g['share_of_families'] for g in got]):.1%}",
                f"{np.mean([g['mean_parents_wages_nis_a_month'] for g in got]):,.0f}",
                "enough" if enough else "too few",
            ]
        )
    lines += table(
        [
            "Children and cell",
            "Fewest source households",
            "Fewest effective",
            "Share of these families",
            "Mean parents' wages, NIS a month",
            "NZ cell floor",
        ],
        rows,
    )
    path = OUT / "retest-tables.md"
    path.write_text("\n".join(lines).rstrip() + "\n")
    print(path)


if __name__ == "__main__":
    main()
