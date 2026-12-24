"""Count what the first version's family types got wrong, and compare results.

A review found the fault after every result was known. The first version gave a
family its type from two facts that don't fit together: the children under 18
the builder put in it, and whether anyone at home, of any age, named its head
or partner as a parent. This script counts the families whose type that got
wrong. It then sets the results of the first version, read from its commit,
beside the corrected ones. It runs no fit.

    python family_fault.py --cache <folder outside the repository>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import donor
import measures
import numpy as np
import retest_fit
import trim_outputs
from retest_report import clear

#: The last commit with the first version's results.
BEFORE = "67c6db83f8"
OUT = donor.HERE.parent / "outputs"
RUNS = ("nz", "no_cap", "cap_10", "thinned")
TYPES = measures.FAMILY_TYPES


def first_version(data: dict) -> dict[str, np.ndarray]:
    """The first version's five flags, which could overlap."""

    children, couple = data["u_children"] > 0, data["u_couple"]
    named = data["u_named_as_parent"]
    return {
        "couple_no_children": couple & ~named,
        "couple_youngest_0_17": couple & children,
        "lone_parent_youngest_0_17": ~couple & children,
        "couple_youngest_18_plus": couple & named & ~children,
        "lone_parent_youngest_18_plus": ~couple & named & ~children,
    }


def count(data: dict, start: np.ndarray, mask: np.ndarray) -> dict:
    homes = np.unique(data["u_hh"][mask])
    return {
        "families": int(mask.sum()),
        "households": len(homes),
        "source_households": len(np.unique(data["hh_source"][homes])),
        "families_at_start_weights": float(start[data["u_hh"][mask]].sum()),
        "percent_of_source_households": 100
        * len(np.unique(data["hh_source"][homes]))
        / len(np.unique(data["hh_source"])),
    }


def fault(data: dict, start: np.ndarray) -> dict:
    old = first_version(data)
    new = {name: data["u_kind"] == kind for name, kind in TYPES.items()}
    children = data["u_children"] > 0
    raised = ~children & data["u_named_as_parent"]
    changed = np.zeros(len(children), dtype=bool)
    for name in TYPES:
        changed |= old[name] != new[name]
    grown = np.isin(data["u_kind"], (donor.COUPLE_GROWN, donor.LONE_GROWN))
    rows = {
        "couple with a child under 18, also counted as childless": children
        & old["couple_no_children"],
        "parent of a child under 18 in another family, or of a minor with "
        "a partner or child, counted as having a youngest child of 18 or over": raised
        & ~data["u_grown_named"],
        "second parent of a grown child whose first parent is in another "
        "family, so the child counted twice": raised & data["u_grown_named"] & ~grown,
        "any family whose type changed": changed,
    }
    assert np.array_equal(sum(rows[k] for k in list(rows)[:3]) > 0, changed)
    weight = start[data["u_hh"]]
    return {
        "rows": [{"what": name, **count(data, start, m)} for name, m in rows.items()],
        "families": len(children),
        "households": len(data["hh_source"]),
        "source_households": len(np.unique(data["hh_source"])),
        "types_at_start_weights": [
            {
                "id": f"families.type.{name}",
                "before": float(weight[old[name]].sum()),
                "after": float(weight[new[name]].sum()),
            }
            for name in TYPES
        ],
        "not_changed": {
            "what": "families still typed by a grown child when every such "
            "child has a partner or child of their own at home. The bureau's "
            "table doesn't say how it counts them",
            **count(data, start, grown & ~data["u_has_unattached"]),
        },
    }


def committed(name: str) -> dict:
    here = f"{BEFORE}:docs/evidence/il-donor-fit/outputs/{name}"
    return json.loads(
        subprocess.run(
            ["git", "-C", str(donor.HERE), "show", here],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )


def spread(draws: list[dict], at: int) -> dict:
    got = [draw["held_out"][at] for draw in draws]
    values = [row["fitted"] for row in got]
    return {
        "start": float(np.mean([row["start"] for row in got])),
        "mean": float(np.mean(values)),
        "lowest": min(values),
        "highest": max(values),
        "draws_passing": sum(row["passes"] for row in got),
    }


def gates(draws: list[dict]) -> dict:
    ess = [d["gates"]["source_household_ess"] for d in draws]
    top = [d["gates"]["max_over_positive_median"] for d in draws]
    return {
        "draws_passing_the_limits": sum(d["gates"]["passes"] for d in draws),
        "effective_source_households": [min(ess), max(ess)],
        "largest_over_median": [min(top), max(top)],
        "largest_fitted_error": max(
            abs(row["relative_error"]) for d in draws for row in d["totals"]
        ),
    }


def round_two(plan: dict) -> dict:
    before = committed("retest-fit.json")
    after = json.loads((OUT / "retest-fit.json").read_text())
    assert before["stamp"]["plan_sha256"] == after["stamp"]["plan_sha256"]
    count = len(after["draws"])
    rows, topics = [], {}
    for at, row in enumerate(plan["held_out"]):
        pair = [spread(fit["draws"], at) for fit in (before, after)]
        rows.append({"id": row["id"], "before": pair[0], "after": pair[1]})
        name = clear(row["topic"])
        topic = topics.setdefault(name, {"figures": 0, "before": 0, "after": 0})
        topic["figures"] += 1
        for when, got in zip(("before", "after"), pair, strict=True):
            topic[when] += got["draws_passing"] == count
    return {
        "plan_sha256": after["stamp"]["plan_sha256"],
        "gates": {
            "before": gates(before["draws"]),
            "after": gates(after["draws"]),
        },
        "topics": topics,
        "held_out": rows,
    }


def round_one() -> list[dict]:
    """Every round-one total whose start or fitted value moved, by run."""

    rows = []
    for run in RUNS:
        before = committed(f"fit-{run}.json")
        after = json.loads((OUT / f"fit-{run}.json").read_text())
        assert before["stamp"]["plan_sha256"] == after["stamp"]["plan_sha256"]
        moved = [
            {
                "id": a["id"],
                "start": [b["start"], a["start"]],
                "relative_error": [b["relative_error"], a["relative_error"]],
            }
            for b, a in zip(before["totals"], after["totals"], strict=True)
            if (b["start"], b["fitted"]) != (a["start"], a["fitted"])
        ]
        rows.append(
            {
                "run": run,
                "gates_unchanged": before["gates"] == after["gates"],
                "totals_that_moved": moved,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    data = donor.load_cache(args.cache)
    plan = json.loads(retest_fit.PLAN.read_text())
    start = donor.design_weights(
        data, 1000 * plan["coverage_factor"]["inputs_thousands"][0]
    )
    out = {
        "status": "A review found the fault after every result was known. The "
        "plans, pass marks, seeds and settings are unchanged.",
        "before_commit": BEFORE,
        "donor_sha256": plan["donor"]["sha256"],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fault": fault(data, start),
        "round_one": round_one(),
        "round_two": round_two(plan),
    }
    trim_outputs.write(OUT / "family-fault.json", out)
    print(json.dumps(out["fault"], indent=1))
    print(json.dumps(out["round_one"], indent=1))
    print(json.dumps(out["round_two"]["gates"], indent=1))
    print(json.dumps(out["round_two"]["topics"], indent=1))


if __name__ == "__main__":
    main()
