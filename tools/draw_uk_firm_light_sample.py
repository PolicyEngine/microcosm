#!/usr/bin/env python3
"""Draw a light sample from a saved UK firm table (microcosm#1705).

Runs ``write_uk_firm_light_sample`` on one ``uk_firms.parquet`` and writes
``uk_firms_light.parquet`` and ``uk_firms_light.receipt.json`` to
``--out-dir``. No build runs, the saved table is only read, and nothing is
published. The same call is the build's ``light_sample_rows`` option.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from microcosm.build.uk_runtime.firm_light_sample import write_uk_firm_light_sample


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--firms", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    written = write_uk_firm_light_sample(
        args.firms, args.out_dir, rows=args.rows, seed=args.seed
    )
    output = written["receipt"]["output"]
    print(
        f"Wrote {output['rows']} firm rows to {written['table_path']}"
        f"\nAlways kept: {output['always_kept_rows']} rows"
        f"\nLargest target miss: {written['receipt']['largest_target_miss']:.2%}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
