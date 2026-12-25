"""Test two explanations for round two's misses, with no new fit.

We ran this after seeing round two's held-out results, so it scores nothing.
The donor's families count every single adult apart, even one who lives with
a parent. The poverty report's families are fewer. This script measures the
same figures again with each single, childless adult joined to the parent they
live with.

The 2023 records carry no line for a cohabiting partner, so some couples read
as lone parents. The script also drops those records, keeps the saved weights
of the rest, and measures mothers and lone parents again.

It reads the saved weights and runs no fit.

    python retest_followup.py --cache <folder>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import donor
import numpy as np
import retest_donor
import retest_fit
import trim_outputs

TOPICS = ("earners.", "income.", "older.")
PARENTS = ("employed_women.", "lone_parents.")
#: Poverty report 2024, appendix table 13, page 73: families poor on income
#: before transfers and taxes, and their share of all families.
POOR_FAMILIES, POOR_FAMILIES_SHARE = 1_234_200, 0.345


def joined(full: dict) -> dict:
    """The donor with single, childless adults in their parent's family."""

    count = len(full["u_hh"])
    target = np.where(
        (full["u_parent_unit"] >= 0) & ~full["u_couple"] & (full["u_children"] == 0),
        full["u_parent_unit"],
        np.arange(count),
    )
    for _ in range(4):
        target = target[target]
    if not np.array_equal(target, target[target]):
        raise SystemExit("A family joins one that joins another.")
    kept = target == np.arange(count)
    row = np.cumsum(kept) - 1
    out = {
        name: values[kept] if name.startswith("u_") else values
        for name, values in full.items()
    }
    out["p_unit"] = row[target[full["p_unit"]]]
    members = np.bincount(out["p_unit"], minlength=int(kept.sum()))
    out["u_members"] = members
    return out


def figures(data: dict, wage: np.ndarray, own: np.ndarray, weights: np.ndarray, plan):
    sums = retest_fit.held_out_sums(data, wage, own)
    if "u_members" in data:
        alone = data["u_members"] == 1
        old = data["p_age"] >= 65
        size = len(weights)
        # Here a family of one is a single person with no grown child at home.
        # They can still share the household with others.
        sums["older.alone"] = tuple(
            np.bincount(data["p_hh"][mask], minlength=size).astype(float)
            for mask in (old & alone[data["p_unit"]], old)
        )
    out = {
        row["id"]: retest_fit.figure(sums[row["id"]], weights, row["unit"])
        for row in plan["held_out"]
        if row["id"].startswith(TOPICS)
    }
    out["families"] = float(weights[data["u_hh"]].sum())
    return out


def without_2023(data: dict, wage: np.ndarray, own, weights: np.ndarray, plan):
    """Mothers and lone parents in the records of the later two survey years."""

    year = np.zeros(len(weights), dtype=int)
    year[data["p_hh"]] = data["p_year"]
    later = weights * (year > 2023)
    sums = retest_fit.held_out_sums(data, wage, own)
    return {
        row["id"]: retest_fit.figure(sums[row["id"]], later, row["unit"])
        for row in plan["held_out"]
        if row["id"].startswith(PARENTS)
    }


def spread(got: list[float]) -> dict:
    return {"mean": float(np.mean(got)), "lowest": min(got), "highest": max(got)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(retest_fit.PLAN.read_text())
    full = retest_donor.load(args.cache)
    together = joined(full)
    draws = []
    for seed in plan["thinning"]["seeds"]:
        rows = []
        for whole in (full, together):
            data, _ = retest_fit.thin(whole, plan, seed)
            start = donor.design_weights(
                data, 1000 * plan["coverage_factor"]["inputs_thousands"][0]
            )
            person, adult = start[data["p_hh"]], data["p_age"] >= 17
            wage = retest_fit.map_money(
                data["p_wage_usd"],
                person,
                (data["p_wage_usd"] > 0) & adult,
                plan["wage_map"],
            )
            own = retest_fit.map_money(
                data["p_self_usd"],
                person,
                (data["p_self_usd"] > 0) & adult,
                plan["self_employment_map"],
            )
            saved = donor.verify_cache(args.cache, f"retest-weights-{seed}.npz")
            with np.load(saved) as stored:
                weights = stored["weights"]
            rows.append(figures(data, wage, own, weights, plan))
            if whole is full:
                later = without_2023(data, wage, own, weights, plan)
        draws.append(
            {"seed": seed, "apart": rows[0], "joined": rows[1], "without_2023": later}
        )
    published = {row["id"]: row for row in plan["held_out"]}
    summary = []
    for name in draws[0]["apart"]:
        row = {"id": name, "published": published.get(name, {}).get("value")}
        for unit in ("apart", "joined"):
            row[unit] = spread([draw[unit][name] for draw in draws])
        summary.append(row)
    out = {
        "status": "Run after round two's held-out results were known. It scores "
        "nothing.",
        "families_implied_by_the_poverty_report": {
            "value": POOR_FAMILIES / POOR_FAMILIES_SHARE,
            "derivation": "our division: 1,234.2 thousand families poor on "
            "income before transfers and taxes in 2024, over their printed 34.5% "
            "share of all families (poverty report 2024, appendix table 13, page "
            "73). The rounding of 34.5% moves it by about 0.15%",
        },
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "plan_sha256": hashlib.sha256(retest_fit.PLAN.read_bytes()).hexdigest(),
        "donor_sha256": plan["donor"]["sha256"],
        "summary": summary,
        "without_2023_records": [
            {
                "id": name,
                "published": published[name]["value"],
                **spread([draw["without_2023"][name] for draw in draws]),
            }
            for name in draws[0]["without_2023"]
        ],
        "draws": draws,
    }
    path = retest_fit.OUT / "retest-followup.json"
    trim_outputs.write(path, out)
    print(out["families_implied_by_the_poverty_report"]["value"])
    for row in summary:
        print(
            row["id"],
            row["published"],
            round(row["apart"]["mean"], 3),
            round(row["joined"]["mean"], 3),
        )
    for row in out["without_2023_records"]:
        print(row["id"], round(row["published"], 3), round(row["mean"], 3))


if __name__ == "__main__":
    main()
