"""Fit one declared run with the repository's calibrator and judge it.

    python fit.py --cache <folder> --run nz [--share 0.1]

A run on a share of source households only checks the code. It writes to the
cache folder, not to ``outputs``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import donor
import measures
import numpy as np
import pandas as pd

from microcosm.calibrate import Target, TargetSet, calibrate
from microcosm.frame import Frame, WeightKind, Weights
from microcosm.frame.schema import EntitySchema


def build_frame(
    data: dict, columns: dict[str, np.ndarray], names: list[str], start: np.ndarray
) -> Frame:
    ids = np.arange(len(start), dtype=np.int64)
    household = pd.DataFrame(
        {"household_id": ids, **{f"m{at}": columns[n] for at, n in enumerate(names)}}
    )
    person = pd.DataFrame(
        {
            "person_id": np.arange(len(data["p_hh"]), dtype=np.int64),
            "person_household_id": data["p_hh"].astype(np.int64),
        }
    )
    return Frame(
        {"person": person, "household": household},
        EntitySchema(group_entities=("household",)),
        {"household": Weights(start, WeightKind.DESIGN)},
    )


def concentration(data: dict, weights: np.ndarray, columns: dict) -> list[dict]:
    """How few source households hold the weight of large families."""

    rows = []
    for name in ("4", "5", "6+", "6", "7+"):
        column = columns[f"families.children.{name}"]
        keep = column > 0
        merged = measures.aggregate_source_weights(
            (weights * column)[keep], data["hh_source"][keep]
        )
        ranked = np.sort(merged)[::-1]
        cumulative = np.cumsum(ranked) / ranked.sum()
        rows.append(
            {
                "children": name,
                "source_households": len(ranked),
                "effective_source_households": measures.kish(ranked),
                "share_of_top_1": float(cumulative[0]),
                "share_of_top_10": float(cumulative[min(9, len(ranked) - 1)]),
                "share_of_top_50": float(cumulative[min(49, len(ranked) - 1)]),
                "source_households_holding_half": int(np.searchsorted(cumulative, 0.5))
                + 1,
                "mean_families_for_each_source_household": float(ranked.mean()),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--share", type=float, default=1.0)
    args = parser.parse_args()
    donor.refuse_repo(args.cache)
    import torch

    torch.set_num_threads(4)
    began = time.monotonic()
    plan = donor.load_plan()
    runs_path = donor.HERE.parent / "outputs" / "runs.json"
    run = json.loads(runs_path.read_text())["runs"][args.run]
    settings, limits = run["settings"], plan["thresholds"]
    data = donor.load_cache(args.cache, args.share)
    thinning = None
    if "thin" in run:
        data, thinning = donor.thin(data, plan, run["thin"])
    people = 1000 * plan["coverage_factor"]["inputs_thousands"][0]
    start = donor.design_weights(data, people)
    wage, wage_receipt = donor.map_wages(data, start, plan)
    columns = measures.household_columns(data, wage, plan)
    fitted = [row for row in plan["totals"] if row["role"] == "fit"]
    names = [row["id"] for row in fitted]
    frame = build_frame(data, columns, names, start)
    targets = TargetSet(
        [
            Target(
                name=row["id"],
                entity="household",
                measure=f"m{at}",
                value=row["value"],
                period=2024,
                source=row["sources"][0]["url"],
            )
            for at, row in enumerate(fitted)
        ]
    )
    result = calibrate(
        frame,
        targets,
        weight_entity="household",
        method="adam",
        max_weight_ratio=settings["max_weight_ratio"],
        epochs=settings["epochs"],
        learning_rate=settings["learning_rate"],
        mass=settings["mass"],
        l2_lambda=settings["l2_lambda"],
        l2_basis=settings["l2_basis"],
        seed=0,
        return_frame=False,
    )
    if result.skipped:
        raise SystemExit(f"The calibrator skipped {len(result.skipped)} totals.")
    weights = np.asarray(result.weights, dtype=float)
    source = data["hh_source"]
    quality = measures.weight_quality(source, weights)
    estimates = {name: float(weights @ column) for name, column in columns.items()}
    estimates |= measures.median_wages(data, wage, weights)
    begin = {name: float(start @ column) for name, column in columns.items()}
    begin |= measures.median_wages(data, wage, start)
    rows = []
    for row in plan["totals"]:
        name = row["id"]
        support = (
            measures.cell_support(source, columns[name], weights)
            if name in columns
            else {}
        )
        support.pop("estimate", None)
        rows.append(
            {
                "id": name,
                "family": row["family"],
                "role": row["role"],
                "unit": row["unit"],
                "published": row["value"],
                "start": begin[name],
                "fitted": estimates[name],
                "relative_error": estimates[name] / row["value"] - 1,
                "within_5_percent": abs(estimates[name] / row["value"] - 1)
                <= limits["fitted_total_within"],
                **support,
            }
        )
    fit_rows = [row for row in rows if row["role"] == "fit"]
    failing = [row["id"] for row in fit_rows if not row["within_5_percent"]]
    demography = [row for row in fit_rows if row["family"] == "people_age_sex"]
    gates = {
        "source_household_ess": {
            "value": quality["source_household_ess"],
            "limit": f"at least {limits['source_household_ess_min']}",
            "passes": quality["source_household_ess"]
            >= limits["source_household_ess_min"],
        },
        "max_over_positive_median": {
            "value": quality["max_over_positive_median"],
            "limit": f"at most {limits['max_over_positive_median_max']}",
            "passes": quality["max_over_positive_median"]
            <= limits["max_over_positive_median_max"],
        },
        "fitted_totals_within_5_percent": {
            "value": len(fit_rows) - len(failing),
            "limit": f"all {len(fit_rows)}",
            "passes": not failing,
            "failing": failing,
        },
    }
    cap = settings["max_weight_ratio"]
    at_cap = None
    if cap is not None:
        large = np.zeros(len(weights), dtype=bool)
        large[data["u_hh"][data["u_children"] >= 5]] = True
        held = weights >= 0.999 * cap * start
        at_cap = {
            "households_at_cap": float(held.mean()),
            "households_with_5_or_more_children_at_cap": float(held[large].mean()),
        }
    repo = donor.HERE.parents[3]
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    out = {
        "run": args.run,
        "share_of_source_households": args.share,
        "stamp": {
            "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "repo_commit": commit,
            "script_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(donor.HERE.glob("*.py"))
            },
            "plan_sha256": hashlib.sha256(donor.PLAN.read_bytes()).hexdigest(),
            "runs_sha256": hashlib.sha256(runs_path.read_bytes()).hexdigest(),
            "donor_sha256": plan["donor"]["sha256"],
            "python": platform.python_version(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("numpy", "pandas", "scipy", "torch")
            },
            "seconds": round(time.monotonic() - began, 1),
        },
        "settings": settings,
        "thinning": thinning,
        "wage_map": wage_receipt,
        "solver": {
            "initial_loss": result.initial_loss,
            "final_loss": result.final_loss,
            "loss_over_last_10_percent_of_epochs": [
                float(np.min(result.loss_trajectory[-settings["epochs"] // 10 :])),
                float(np.max(result.loss_trajectory[-settings["epochs"] // 10 :])),
            ],
        },
        "passes": all(gate["passes"] for gate in gates.values()),
        "gates": gates,
        "nz_2_percent_demography": {
            "within": sum(
                abs(row["relative_error"]) <= limits["demography_within_nz"]
                for row in demography
            ),
            "of": len(demography),
        },
        "weight_quality": quality,
        "weight_quality_of_kept_households_at_start": measures.weight_quality(
            source, start
        ),
        "people": float(weights[data["p_hh"]].sum()),
        "at_cap": at_cap,
        "large_family_concentration": concentration(data, weights, columns),
        "totals": rows,
        "families_by_children_and_wages": measures.family_cells(
            data, wage, weights, donor.average_wage(plan)
        ),
    }
    if args.share < 1:
        path = args.cache / f"sample-fit-{args.run}.json"
    else:
        path = donor.HERE.parent / "outputs" / f"fit-{args.run}.json"
        name = f"weights-{args.run}.npz"
        np.savez(args.cache / name, weights=weights, start=start)
        donor.bind(args.cache, name, plan["donor"]["sha256"])
    path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(path)
    print(json.dumps(gates, indent=1, default=float))


if __name__ == "__main__":
    main()
