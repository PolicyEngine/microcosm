"""Measure the donor's support for each cell at its starting weights, before a fit.

python support.py --cache <folder>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import donor
import measures
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    plan = donor.load_plan()
    data = donor.load_cache(args.cache)
    people = 1000 * plan["coverage_factor"]["inputs_thousands"][0]
    start = donor.design_weights(data, people)
    wage, wage_receipt = donor.map_wages(data, start, plan)
    columns = measures.household_columns(data, wage, plan)
    source = data["hh_source"]
    rows = []
    for total in plan["totals"]:
        if total["id"] not in columns:
            continue
        found = measures.cell_support(source, columns[total["id"]], start)
        rows.append(
            {
                "id": total["id"],
                "role": total["role"],
                "published": total["value"],
                "published_over_start": total["value"] / found["estimate"],
                "reachable_at_nz_cap": total["value"]
                <= plan["nz_settings"]["max_weight_ratio"] * found["estimate"],
                **found,
            }
        )
    receipt = json.loads((args.cache / "receipt.json").read_text())
    receipt.pop("cache_sha256")
    children = data["u_children"]
    lone = {}
    for year in np.unique(data["p_year"]):
        year_of_home = np.zeros(len(source), dtype=int)
        year_of_home[data["p_hh"]] = data["p_year"]
        mask = (children > 0) & (year_of_home[data["u_hh"]] == year)
        weights = start[data["u_hh"]][mask]
        lone[str(year)] = float(np.average(~data["u_couple"][mask], weights=weights))
    out = {
        "written": plan["written"],
        "donor": receipt,
        "starting_weights": "equal weight for each source household, copies "
        "sharing it, scaled to the published population",
        "starting_quality": measures.weight_quality(source, start),
        "starting_mean_household_size": float(people / start.sum()),
        "wage_map": wage_receipt,
        "lone_parent_share_of_families_with_children_by_source_year": lone,
        "totals": rows,
        "families_by_children_and_wages": measures.family_cells(
            data, wage, start, donor.average_wage(plan)
        ),
    }
    path = donor.HERE.parent / "outputs" / "support.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(path)


if __name__ == "__main__":
    main()
