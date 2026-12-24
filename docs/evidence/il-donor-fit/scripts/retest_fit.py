"""Fit round two for every declared random draw and score the held-out totals.

    python retest_fit.py --cache <folder> [--check]

``--check`` fits one undeclared draw on a tenth of the donor to test the code.
It prints no held-out figure and writes nothing.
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
import retest_donor
from fit import build_frame

from microcosm.calibrate import Target, TargetSet, calibrate
from microcosm.frame.transport import quantile_map

OUT = donor.HERE.parent / "outputs"
PLAN = OUT / "retest-plan.json"
#: The average wage in NIS a month, as in round one's plan.
AVERAGE_WAGE = 13514
CLASSES = ("0", "1", "2", "3", "4", "5", "6", "7+")


def thin(data: dict, plan: dict, seed: int) -> tuple[dict, dict]:
    """Keep every family of five or more children and a share of the rest."""

    value = {row["id"]: row["value"] for row in plan["totals"]}
    need = {name: value.get(f"families.children.{name}") for name in CLASSES}
    homes = sum(v for name, v in value.items() if name.startswith("households.size."))
    need["0"] = homes - sum(v for v in need.values() if v)
    largest = np.zeros(int(data["hh_source"].max()) + 1, dtype=int)
    np.maximum.at(largest, data["hh_source"][data["u_hh"]], data["u_children"])
    largest = np.minimum(largest, 7)
    counts = np.bincount(largest, minlength=8)
    start = need["7+"] / counts[7] / plan["thinning"]["start_ratio_of_7_plus"]
    rates = np.array(
        [
            1.0 if at >= 5 else min(1.0, need[name] / (counts[at] * start))
            for at, name in enumerate(CLASSES)
        ]
    )
    picked = np.random.default_rng(seed).random(len(largest)) < rates[largest]
    return donor.subset(data, picked), {
        "source_households_kept": int(picked.sum()),
        "share_kept_by_children": dict(zip(CLASSES, rates.round(4), strict=True)),
        "kept_by_children": dict(
            zip(
                CLASSES, np.bincount(largest[picked], minlength=8).tolist(), strict=True
            )
        ),
    }


def map_money(
    dollars: np.ndarray, weights: np.ndarray, earner: np.ndarray, shape: dict
) -> np.ndarray:
    """The Israeli amount at the same rank, with the plan's band shapes."""

    bands = shape["bands_nis_a_year"]
    shares = [row["share"] for row in bands]
    shares[-1] = 1.0 - sum(shares[:-1])
    flat = quantile_map(
        dollars[earner],
        weights[earner],
        [
            {"lower": row["lower"], "upper": row["upper"], "share": share}
            for row, share in zip(bands, shares, strict=True)
        ],
        interpolation={"method": "pareto", "alpha": shape["pareto_alpha"]},
    )
    edges = np.array([row["lower"] for row in bands], dtype=float)
    at = np.searchsorted(edges, flat, side="left") - 1
    inside = at < len(bands) - 1
    low = edges[at[inside]]
    width = edges[at[inside] + 1] - low
    bent = flat.copy()
    bent[inside] = low + width * ((flat[inside] - low) / width) ** shape["power"]
    out = np.zeros(len(dollars))
    out[earner] = bent
    return out


def fitted_columns(data: dict, wage: np.ndarray, plan: dict) -> dict[str, np.ndarray]:
    """Round one's columns and the four that round two adds."""

    first = donor.load_plan()
    out = measures.household_columns(data, wage, first)
    n = len(data["hh_source"])
    adult = data["p_age"] >= 17
    own = (data["p_self_usd"] != 0) & adult
    for sex, is_sex in (("men", ~data["p_female"]), ("women", data["p_female"])):
        out[f"workers.self_employed.{sex}"] = np.bincount(
            data["p_hh"][own & is_sex], minlength=n
        ).astype(float)
        out[f"workers.all_workers.{sex}"] = np.bincount(
            data["p_hh"][(own | (wage > 0)) & is_sex], minlength=n
        ).astype(float)
    return {row["id"]: out[row["id"]] for row in plan["totals"]}


def held_out_sums(data: dict, wage: np.ndarray, own_income: np.ndarray) -> dict:
    """Each held-out figure as sums over households: part over whole.

    An income ratio has four sums: one mean over another.
    """

    n = len(data["hh_source"])

    def people(mask, values=None):
        weights = None if values is None else values[mask]
        return np.bincount(data["p_hh"][mask], weights, n).astype(float)

    def families(mask, values=None):
        weights = None if values is None else values[mask]
        return np.bincount(data["u_hh"][mask], weights, n).astype(float)

    age, women = data["p_age"], data["p_female"]
    unit, children, couple = data["p_unit"], data["u_children"], data["u_couple"]
    adult = ~data["p_child"]
    size = len(data["u_hh"])
    works = (age >= 17) & ((wage > 0) | (data["p_self_usd"] != 0))
    earners = np.bincount(unit[adult & works], minlength=size)
    income = np.bincount(unit[adult], (wage + own_income)[adult], size)
    every = np.ones(size, dtype=bool)
    prime = (data["u_head_age"] >= 25) & (data["u_head_age"] <= 64)
    out = {}
    for name, mask in (
        ("none", earners == 0),
        ("one", earners == 1),
        ("two_or_more", earners >= 2),
    ):
        out[f"earners.head_25_64.{name}"] = (families(prime & mask), families(prime))
        if name != "none":
            out[f"earners.all.{name}"] = (families(mask), families(every))

    def mean(mask):
        return families(mask, income), families(mask)

    few = (children >= 1) & (children <= 3)
    for name, top, bottom in (
        ("four_or_more_over_one_to_three", children >= 4, few),
        ("five_or_more_over_one_to_three", children >= 5, few),
        ("lone_parent_over_with_children", (children > 0) & ~couple, children > 0),
        ("one_earner_over_two", earners == 1, earners >= 2),
    ):
        out[f"income.{name}"] = (*mean(top), *mean(bottom))

    single = (children == 0) & ~couple
    old = age >= 65
    out["older.alone"] = (people(old & single[unit]), people(old))

    grown = women & (age >= 15)
    now, own, youngest = (
        data["p_employed_now"],
        data["p_own_children"],
        data["p_youngest_own_child"],
    )
    groups = {
        "children.none": own == 0,
        "children.1": own == 1,
        "children.2": own == 2,
        "children.3": own == 3,
        "children.4+": own >= 4,
        "youngest.0-1": youngest <= 1,
        "youngest.2-4": (youngest >= 2) & (youngest <= 4),
        "youngest.5-9": (youngest >= 5) & (youngest <= 9),
        "youngest.10-14": (youngest >= 10) & (youngest <= 14),
    }
    for name, mask in groups.items():
        out[f"employed_women.{name}"] = (
            people(grown & mask & now),
            people(grown & mask),
        )

    employed = people((age >= 15) & now)
    minors = people(age <= 17)
    has = minors > 0

    def part(mask, whole, values=None):
        values = np.ones(n) if values is None else values
        return values * mask, values * whole

    everyone = np.ones(n, dtype=bool)
    levels = {
        "one": employed == 1,
        "two": employed == 2,
        "three_or_more": employed >= 3,
    }
    out["employed_homes.any"] = part(employed > 0, everyone)
    for name, mask in levels.items():
        out[f"employed_homes.{name}"] = part(mask, employed > 0)
        out[f"children_per_home.{name}"] = (minors * mask, (mask & has).astype(float))
    out["employed_homes.with_children"] = part(has & (employed > 0), has)
    out["employed_homes.children_with_none"] = part(employed == 0, has, minors)
    out["employed_homes.children_with_one"] = part(employed == 1, employed > 0, minors)

    lone = (children > 0) & ~couple
    head = data["u_head_age"]
    for name, mask in (
        ("women", data["u_head_female"]),
        ("under_35", head <= 34),
        ("55_or_over", head >= 55),
    ):
        out[f"lone_parents.{name}"] = (families(lone & mask), families(lone))
    out["lone_parents.children"] = (
        families(lone, children.astype(float)),
        families(lone),
    )
    return out


def figure(sums: tuple, weights: np.ndarray, unit: str) -> float:
    totals = [float(weights @ column) for column in sums]
    value = totals[0] / totals[1]
    if len(totals) == 4:
        value /= totals[2] / totals[3]
    return 100 * value if unit == "percent" else value


def explained(sums: tuple, weights: np.ndarray, columns: np.ndarray) -> float:
    """How closely a small move in a held-out figure tracks the fitted columns.

    The figure's first-order response to the weights is one household column,
    its influence. This is the weighted share of that column's variation that
    a linear mix of the fitted columns explains, at the fitted weights. It is
    a local measure. At 1 the fitted totals would fix a share, which is one sum
    over another. They would not fix a ratio of two means, whose influence
    changes as the weights move.
    """

    totals = [float(weights @ column) for column in sums]
    signs = (1, -1, -1, 1)
    influence = sum(
        sign * column / total
        for sign, column, total in zip(signs, sums, totals, strict=False)
    )
    root = np.sqrt(weights)
    left, right = columns * root[:, None], influence * root
    answer = np.linalg.lstsq(left, right, rcond=None)[0]
    rest = right - left @ answer
    middle = influence - np.average(influence, weights=weights)
    return float(1 - rest @ rest / (weights @ middle**2))


def passes(row: dict, value: float, marks: dict) -> bool:
    gap = abs(value - row["value"])
    if row["unit"] == "percent":
        rule = marks["held_out_percent"]
        return gap <= min(rule["points"], rule["relative"] * row["value"])
    return gap <= marks["held_out_other"]["relative"] * row["value"]


def one_draw(full: dict, plan: dict, seed: int, cache: Path | None = None) -> dict:
    data, thinning = thin(full, plan, seed)
    settings, limits = plan["settings"], plan["thresholds"]
    start = donor.design_weights(
        data, 1000 * plan["coverage_factor"]["inputs_thousands"][0]
    )
    person = start[data["p_hh"]]
    adult = data["p_age"] >= 17
    wage = map_money(
        data["p_wage_usd"], person, (data["p_wage_usd"] > 0) & adult, plan["wage_map"]
    )
    own = map_money(
        data["p_self_usd"],
        person,
        (data["p_self_usd"] > 0) & adult,
        plan["self_employment_map"],
    )
    columns = fitted_columns(data, wage, plan)
    names = list(columns)
    result = calibrate(
        build_frame(data, columns, names, start),
        TargetSet(
            [
                Target(
                    name=row["id"],
                    entity="household",
                    measure=f"m{at}",
                    value=row["value"],
                    period=2024,
                    source=row["sources"][0]["url"],
                )
                for at, row in enumerate(plan["totals"])
            ]
        ),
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
    if cache is not None:
        name = f"retest-weights-{seed}.npz"
        np.savez(cache / name, weights=weights)
        donor.bind(cache, name, plan["donor"]["sha256"])
    source = data["hh_source"]
    quality = measures.weight_quality(source, weights)
    fits = [
        {
            "id": row["id"],
            "start": float(start @ columns[row["id"]]),
            "fitted": float(weights @ columns[row["id"]]),
            "relative_error": float(weights @ columns[row["id"]]) / row["value"] - 1,
        }
        for row in plan["totals"]
    ]
    failing = [
        row["id"]
        for row in fits
        if abs(row["relative_error"]) > limits["fitted_total_within"]
    ]
    ages = [row for row in fits if row["id"].startswith("people.")]
    sums = held_out_sums(data, wage, own)
    matrix = np.column_stack([columns[name] for name in names])
    held = []
    for row in plan["held_out"]:
        value = figure(sums[row["id"]], weights, row["unit"])
        whole = sums[row["id"]][1]
        support = measures.cell_support(source, whole, weights)
        held.append(
            {
                "id": row["id"],
                "start": figure(sums[row["id"]], start, row["unit"]),
                "fitted": value,
                "passes": passes(row, value, plan["pass_marks"]),
                "explained_by_fitted_totals": explained(
                    sums[row["id"]], weights, matrix
                ),
                "source_households": support["source_households"],
                "effective_source_households": support["effective_source_households"],
            }
        )
    cap = settings["max_weight_ratio"]
    seven = np.zeros(len(weights), dtype=bool)
    seven[data["u_hh"][data["u_children"] >= 7]] = True
    return {
        "seed": seed,
        "thinning": thinning,
        "wage_mean_at_start_nis_a_month": float(
            np.average(wage[wage > 0], weights=person[wage > 0]) / 12
        ),
        "loss": [result.initial_loss, result.final_loss],
        "gates": {
            "source_household_ess": quality["source_household_ess"],
            "max_over_positive_median": quality["max_over_positive_median"],
            "fitted_totals_within_5_percent": len(fits) - len(failing),
            "failing": failing,
            "passes": bool(
                quality["source_household_ess"] >= limits["source_household_ess_min"]
                and quality["max_over_positive_median"]
                <= limits["max_over_positive_median_max"]
                and not failing
            ),
        },
        "age_cells_within_2_percent": sum(
            abs(row["relative_error"]) <= limits["demography_within_nz"] for row in ages
        ),
        "households_with_7_or_more_children_at_cap": float(
            (weights[seven] >= 0.999 * cap * start[seven]).mean()
        ),
        "totals": fits,
        "held_out": held,
        "linked": measures.median_wages(data, wage, weights)
        | {
            "families": float(weights[data["u_hh"]].sum()),
            "lone_parents_percent_of_families_with_children": float(
                100
                * weights[data["u_hh"]][
                    (data["u_children"] > 0) & ~data["u_couple"]
                ].sum()
                / weights[data["u_hh"]][data["u_children"] > 0].sum()
            ),
        },
        "families_by_children_and_wages": measures.family_cells(
            data, wage, weights, AVERAGE_WAGE
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    donor.refuse_repo(args.cache)
    import torch

    torch.set_num_threads(4)
    plan = json.loads(PLAN.read_text())
    full = retest_donor.load(args.cache)
    if args.check:
        count = int(full["hh_source"].max()) + 1
        some = np.random.default_rng(99).random(count) < 0.1
        draw = one_draw(donor.subset(full, some), plan, 99)
        assert [row["id"] for row in draw["held_out"]] == [
            row["id"] for row in plan["held_out"]
        ]
        assert all(np.isfinite(row["fitted"]) for row in draw["held_out"])
        print("ok", len(draw["totals"]), len(draw["held_out"]), "wage mean at start")
        print(draw["wage_mean_at_start_nis_a_month"])
        return
    began = time.monotonic()
    draws = []
    for seed in plan["thinning"]["seeds"]:
        draws.append(one_draw(full, plan, seed, args.cache))
        gates = {k: v for k, v in draws[-1]["gates"].items()}
        print(seed, json.dumps(gates, default=float), flush=True)
    commit = subprocess.run(
        ["git", "-C", str(donor.HERE.parents[3]), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    out = {
        "stamp": {
            "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "repo_commit": commit,
            "script_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(donor.HERE.glob("*.py"))
            },
            "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
            "donor_sha256": plan["donor"]["sha256"],
            "python": platform.python_version(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("numpy", "pandas", "scipy", "torch")
            },
            "seconds": round(time.monotonic() - began, 1),
        },
        "draws": draws,
    }
    path = OUT / "retest-fit.json"
    path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(path)


if __name__ == "__main__":
    main()
