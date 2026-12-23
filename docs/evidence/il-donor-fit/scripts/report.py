"""Print the README's tables from the committed results: ``outputs/tables.md``."""

from __future__ import annotations

import json

import donor

OUT = donor.HERE.parent / "outputs"
CELLS = {
    "all": "All",
    "no_parent_with_wages": "No parent has wages",
    "one_parent_with_wages": "One parent has wages",
    "two_parents_with_wages": "Both parents have wages",
    "parents_wages_up_to_average_wage": "Parents' wages up to the average wage",
    "parents_wages_1_to_2_average_wages": "Parents' wages 1 to 2 average wages",
    "parents_wages_above_2_average_wages": "Parents' wages above 2 average wages",
    "lone_parent": "Lone parent",
}


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    line = "| " + " | ".join(head) + " |"
    rule = "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"
    return [line, rule, *("| " + " | ".join(row) + " |" for row in rows), ""]


def main() -> None:
    plan = donor.load_plan()
    limits = plan["thresholds"]
    support = json.loads((OUT / "support.json").read_text())
    runs = list(json.loads((OUT / "runs.json").read_text())["runs"])
    fits = {name: json.loads((OUT / f"fit-{name}.json").read_text()) for name in runs}
    lines = ["<!-- Written by scripts/report.py. -->", "", "## Gates", ""]
    head = ["", *(f"`{name}`" for name in runs)]
    gates = {name: fit["gates"] for name, fit in fits.items()}

    def verdict(gate: dict) -> str:
        return "pass" if gate["passes"] else "**fail**"

    rows = [
        ["Source households used"]
        + [f"{f['weight_quality']['source_households']:,}" for f in fits.values()],
        [
            f"Effective source households (at least {limits['source_household_ess_min']:,})"
        ]
        + [
            f"{g['source_household_ess']['value']:,.0f} "
            f"{verdict(g['source_household_ess'])}"
            for g in gates.values()
        ],
        [
            f"Largest over median weight (at most {limits['max_over_positive_median_max']})"
        ]
        + [
            f"{g['max_over_positive_median']['value']:.2f} "
            f"{verdict(g['max_over_positive_median'])}"
            for g in gates.values()
        ],
        ["Fitted totals within 5%"]
        + [
            f"{g['fitted_totals_within_5_percent']['value']} of 58 "
            f"{verdict(g['fitted_totals_within_5_percent'])}"
            for g in gates.values()
        ],
        ["Fitted age cells within 2%"]
        + [
            f"{f['nz_2_percent_demography']['within']} of "
            f"{f['nz_2_percent_demography']['of']}"
            for f in fits.values()
        ],
    ]
    lines += table(head, rows)

    by_id = {
        name: {row["id"]: row for row in fit["totals"]} for name, fit in fits.items()
    }

    def errors(ids: list[str]) -> list[list[str]]:
        return [
            [f"`{key}`", f"{by_id[runs[0]][key]['published']:,.0f}"]
            + [f"{by_id[name][key]['relative_error']:+.1%}" for name in runs]
            for key in ids
        ]

    held = [row["id"] for row in plan["totals"] if row["role"] == "held_out"]
    fitted = [row["id"] for row in plan["totals"] if row["role"] == "fit"]
    head = ["Total", "Published", *(f"`{name}`" for name in runs)]
    lines += ["## Held-out totals, error after the fit", "", *table(head, errors(held))]
    lines += ["## Fitted totals, error after the fit", "", *table(head, errors(fitted))]

    lines += ["## Support before any fit", ""]
    rows = [
        [
            f"`{row['id']}`",
            f"{row['published']:,.0f}",
            f"{row['source_households']:,}",
            f"{row['effective_source_households']:,.0f}",
            f"{row['published_over_start']:.2f}",
        ]
        for row in support["totals"]
    ]
    lines += table(
        [
            "Total",
            "Published",
            "Source households",
            "Effective source households",
            "Published over start",
        ],
        rows,
    )

    for name in ("no_cap", "thinned"):
        fit = fits[name]
        lines += [f"## Large families after the `{name}` fit", ""]
        rows = [
            [
                row["children"],
                f"{row['source_households']:,}",
                f"{row['effective_source_households']:,.0f}",
                f"{row['share_of_top_10']:.1%}",
                f"{row['share_of_top_50']:.1%}",
                f"{row['source_households_holding_half']:,}",
                f"{row['mean_families_for_each_source_household']:,.0f}",
            ]
            for row in fit["large_family_concentration"]
        ]
        lines += table(
            [
                "Children",
                "Source households",
                "Effective",
                "Weight held by top 10",
                "Weight held by top 50",
                "Source households holding half",
                "Mean families each stands for",
            ],
            rows,
        )
        rows = []
        for cell in fit["families_by_children_and_wages"]:
            if cell["children"] not in ("4", "5", "6+", "7+"):
                continue
            thin = (
                cell["effective_source_households"] < limits["cell_ess_min"]
                or cell["largest_source_share"] > limits["cell_single_donor_share_max"]
            )
            rows.append(
                [
                    f"{cell['children']}: {CELLS[cell['cell']]}",
                    f"{cell['source_households']:,}",
                    f"{cell['effective_source_households']:,.0f}",
                    f"{cell['share_of_families']:.1%}",
                    f"{cell['mean_parents_wages_nis_a_month']:,.0f}",
                    "too few" if thin else "enough",
                ]
            )
        lines += table(
            [
                "Children and cell",
                "Source households",
                "Effective",
                "Share of these families",
                "Mean parents' wages, NIS a month",
                "NZ cell floor",
            ],
            rows,
        )
    path = OUT / "tables.md"
    path.write_text("\n".join(lines).rstrip() + "\n")
    print(path)


if __name__ == "__main__":
    main()
