"""Measure the family cells again on the saved weights, with no new fit.

A second review found two faults in the cell check. It counted a household once
for each of its families in a cell, where New Zealand counts it once. And it
let cells with no wages meet limits on wages, where New Zealand suppresses them.

This script takes the three result files that hold family cells as they stood
at commit ``BEFORE``. It rebuilds each run from the cached donor arrays and the
saved weights. It stops unless every cell figure that the faults don't touch
comes out as it was. It then replaces the cells, adds a record of how, and
leaves the rest of each file alone.

The fit scripts write the corrected cells themselves, so a new fit doesn't need
this script.

    python recompute_cells.py --cache <folder outside the repository>
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import donor
import measures
import numpy as np
import retest_donor
import retest_fit
import trim_outputs

#: The last commit whose result files hold the faulty cells.
BEFORE = "b2fd101382"
OUT = donor.HERE.parent / "outputs"
CELLS = trim_outputs.CELLS
#: Old names of the two figures that keep their values.
RENAMED = {
    "largest_source_wage_share": "maximum_single_donor_dollar_share",
    "wage_contribution_cv": "contribution_cv",
}
SCRIPTS = (
    "donor.py",
    "measures.py",
    "recompute_cells.py",
    "retest_donor.py",
    "retest_fit.py",
    "trim_outputs.py",
)


def git(*words: str) -> str:
    return subprocess.run(
        ["git", "-C", str(donor.HERE), *words],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def before(name: str) -> dict:
    return json.loads(
        git("show", f"{BEFORE}:docs/evidence/il-donor-fit/outputs/{name}")
    )


def by_families(data: dict, wage: np.ndarray, weights: np.ndarray, average: float):
    """The faulty effective size of each cell, to show the inputs are the same."""

    masks = measures.cell_masks(data, wage, average)
    unit = weights[data["u_hh"]]
    source = data["hh_source"][data["u_hh"]]
    return {
        key: measures.cell_support(source, mask.astype(float), unit)[
            "effective_source_households"
        ]
        for key, mask in masks.items()
    }


def replace(old: list[dict], new: list[dict], sizes: dict) -> list[dict]:
    """The new cells for the old rows, after checking what must not move."""

    found = {(row["children"], row["cell"]): row for row in new}
    out = []
    for row in old:
        key = (row["children"], row["cell"])
        got = found[key]
        same = {**row, "effective_source_households": sizes[key]}
        for was in row:
            if was != "effective_source_households":
                same[was] = got[RENAMED.get(was, was)]
            if row[was] is None and got["structural_zero"]:
                same[was] = None
        if same != row:
            raise SystemExit(f"{key} doesn't match the cell of the saved run.")
        out.append(got)
    return trim_outputs.only(out, trim_outputs.CELL)


def round_one(cache: Path, name: str) -> list[dict]:
    plan = donor.load_plan()
    run = json.loads((OUT / "runs.json").read_text())["runs"][name]
    data = donor.load_cache(cache)
    if "thin" in run:
        data, _ = donor.thin(data, plan, run["thin"])
    start = donor.design_weights(
        data, 1000 * plan["coverage_factor"]["inputs_thousands"][0]
    )
    wage, _ = donor.map_wages(data, start, plan)
    with np.load(donor.verify_cache(cache, f"weights-{name}.npz")) as stored:
        if not np.array_equal(stored["start"], start):
            raise SystemExit("The start weights aren't those of the saved run.")
        weights = stored["weights"]
    average = donor.average_wage(plan)
    return replace(
        before(f"fit-{name}.json")[CELLS],
        measures.family_cells(data, wage, weights, average),
        by_families(data, wage, weights, average),
    )


def round_two(cache: Path) -> list[list[dict]]:
    plan = json.loads(retest_fit.PLAN.read_text())
    full = retest_donor.load(cache)
    out = []
    for draw in before("retest-fit.json")["draws"]:
        data, _ = retest_fit.thin(full, plan, draw["seed"])
        start = donor.design_weights(
            data, 1000 * plan["coverage_factor"]["inputs_thousands"][0]
        )
        wage = retest_fit.map_money(
            data["p_wage_usd"],
            start[data["p_hh"]],
            (data["p_wage_usd"] > 0) & (data["p_age"] >= 17),
            plan["wage_map"],
        )
        saved = donor.verify_cache(cache, f"retest-weights-{draw['seed']}.npz")
        with np.load(saved) as stored:
            weights = stored["weights"]
        out.append(
            replace(
                draw[CELLS],
                measures.family_cells(data, wage, weights, retest_fit.AVERAGE_WAGE),
                by_families(data, wage, weights, retest_fit.AVERAGE_WAGE),
            )
        )
        print("draw", draw["seed"], flush=True)
    return out


def record(cache: Path, weights: list[str]) -> dict:
    return {
        "what": f"The rows of {CELLS} were measured again on the saved weights, "
        "with no new fit. Everything else in this file, its stamp included, is as "
        f"it was at commit {BEFORE}.",
        "script": "scripts/recompute_cells.py",
        "repo_commit": git("rev-parse", "HEAD").strip(),
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "script_sha256": {
            name: donor.file_sha256(donor.HERE / name) for name in SCRIPTS
        },
        "nz_checks_sha256": donor.file_sha256(measures.NZ_CHECKS),
        "saved_weights_sha256": {
            name: donor.file_sha256(cache / name) for name in weights
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    donor.refuse_repo(args.cache)
    if git("status", "--porcelain", "--", ".", str(donor.HERE.parents[3] / "packages")):
        raise SystemExit("Commit the scripts first, so the record names them.")
    for name in ("no_cap", "thinned"):
        cells = round_one(args.cache, name)
        file = before(f"fit-{name}.json")
        file[CELLS] = cells
        file["cells_recomputed"] = record(args.cache, [f"weights-{name}.npz"])
        trim_outputs.write(OUT / f"fit-{name}.json", file)
        print(name, flush=True)
    file = before("retest-fit.json")
    for draw, cells in zip(file["draws"], round_two(args.cache), strict=True):
        draw[CELLS] = cells
    file["cells_recomputed"] = record(
        args.cache, [f"retest-weights-{draw['seed']}.npz" for draw in file["draws"]]
    )
    trim_outputs.write(OUT / "retest-fit.json", file)


if __name__ == "__main__":
    main()
