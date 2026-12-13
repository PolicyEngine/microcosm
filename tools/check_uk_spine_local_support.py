#!/usr/bin/env python3
"""Check a built UK spine's support of the plain-fact local cells (microcosm#1815).

A dense build refuses a nonzero local target that no household of its pool
supports, but only at its problem node, hours in. For the cells whose support
is a plain fact of the spine's stored household table (council tax bands and
tenures by local authority, household counts by local authority and by
constituency), this tool gives the same verdict in seconds, with no engine:
run it on a spine as soon as it is built, before a dense build binds it. The
dense build's own preparation runs the same check
(``uk_runtime.local_support_preflight``).

It reads the spine's household table and the committed local target
membership and contract. It prints how many cells it checked, or the
refusal, which names areas and metrics that no household supports. The
output is for this machine: do not publish it.

Exit status 0 where every cell is supported, 1 where one is not.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _levels(value: str) -> tuple[str, ...] | None:
    return None if value == "all" else tuple(value.split(","))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--input-h5", type=Path, required=True, help="the built spine's checkpoint"
    )
    parser.add_argument(
        "--target-geographies",
        type=_levels,
        default=None,
        help="the dense build's levels, all by default (as build_uk_full.py)",
    )
    parser.add_argument(
        "--households-only",
        action="store_true",
        help="check the Census household counts by constituency alone",
    )
    args = parser.parse_args(argv)

    from microcosm.build.uk_runtime.local_support_preflight import (
        require_uk_spine_supports_plain_fact_cells,
        uk_build_plain_fact_scope,
    )
    from microcosm.build.uk_runtime.national_frame import load_uk_national_frame

    grains, metrics = uk_build_plain_fact_scope(
        args.target_geographies, households_only=args.households_only
    )
    if not grains:
        print("no local level the check reads is requested; nothing checked")
        return 0
    frame, _ = load_uk_national_frame(args.input_h5)
    try:
        checked = require_uk_spine_supports_plain_fact_cells(
            frame.table("household"), grains=grains, metrics=metrics
        )
    except ValueError as refusal:
        print(f"refused: {refusal}", file=sys.stderr)
        return 1
    print(
        f"every one of {checked['cells_checked']} active plain-fact cells has a "
        f"supporting household (grains {checked['grains']}; "
        f"{len(checked['metrics'])} metrics)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
