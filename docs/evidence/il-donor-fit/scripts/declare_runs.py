"""Write the four runs before any of them starts: ``outputs/runs.json``."""

from __future__ import annotations

import json

import donor

RUNS = {
    "nz": {
        "why": "New Zealand's settings, unchanged.",
        "change": {},
    },
    "no_cap": {
        "why": "Shows whether support or the cap binds.",
        "change": {"max_weight_ratio": None},
    },
    "cap_10": {
        "why": "The smallest round cap that lets families with six or more "
        "children reach their total. They need 8.5 times their start weight.",
        "change": {"max_weight_ratio": 10},
    },
    "thinned": {
        "why": "New Zealand's settings on a donor that keeps every large "
        "family and a random share of smaller ones, so large families need less "
        "extra weight. The class sizes come from fitted totals only.",
        "change": {},
        "thin": {"start_ratio_of_6_plus": 2.5, "seed": 20261223},
    },
}


def main() -> None:
    plan = donor.load_plan()
    out = {
        "written": plan["written"],
        "declared": "after the donor's support was measured, before any fit",
        "runs": {
            name: {**run, "settings": {**plan["nz_settings"], **run["change"]}}
            for name, run in RUNS.items()
        },
    }
    path = donor.HERE.parent / "outputs" / "runs.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(path)


if __name__ == "__main__":
    main()
