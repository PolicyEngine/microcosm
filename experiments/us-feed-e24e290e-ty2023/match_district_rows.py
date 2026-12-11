"""Match the district rows of two registry snapshots by seat and measure.

Usage:
    uv run python experiments/us-feed-e24e290e-ty2023/match_district_rows.py \\
        <before.jsonl.gz> <after.jsonl.gz> <out.json>

The snapshots are those that ``tools/compare_us_target_registries.py write``
writes. The move of the IRS SOI district file from tax year 2022 to tax year
2023 (microcosm#1760) changes the file's record-set spec id
(``irs_soi.congressional_district_2022.all_returns.v1`` to
``irs_soi.congressional_district_2023.all_returns.v1``). The compile reads the
two as two sources, so ``compare_us_target_registries.py compare`` shows every
district row as gone and new. Both files reach the 119th Congress's seats
through a crosswalk, so this script matches the district rows of the two
snapshots by seat (``ledger_geography_id``) and measure
(``ledger_layout_measure_id``) and writes the counts and the value ratios.
"""

from __future__ import annotations

import gzip
import json
import statistics
import sys
from collections import Counter
from pathlib import Path


def district_rows(path: str) -> tuple[dict, dict[tuple[str, str], dict]]:
    """The snapshot's header and its district-file rows, by seat and measure."""

    rows: dict[tuple[str, str], dict] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        header = json.loads(next(handle))
        if header.get("kind") != "us_target_registry_snapshot":
            raise ValueError(f"{path} is not a registry snapshot.")
        for line in handle:
            record = json.loads(line)
            metadata = record["metadata"]
            if metadata.get("ledger_geography_level") != "congressional_district":
                continue
            if ".congressional_district_" not in metadata.get(
                "ledger_layout_record_set_id", ""
            ):
                continue
            key = (
                metadata["ledger_geography_id"],
                metadata["ledger_layout_measure_id"],
            )
            if key in rows:
                raise ValueError(f"{path} holds {key} twice.")
            rows[key] = record
    return header, rows


def main() -> int:
    before_path, after_path, out_path = sys.argv[1:4]
    (before_header, before), (after_header, after) = (
        district_rows(before_path),
        district_rows(after_path),
    )
    matched = sorted(set(before) & set(after))
    ratios = sorted(
        (after[key]["value"] / before[key]["value"], key)
        for key in matched
        if before[key]["value"]
    )
    values = [ratio for ratio, _ in ratios]
    twentieths = statistics.quantiles(values, n=20)

    def by_measure_and_state(keys: set[tuple[str, str]]) -> dict[str, dict]:
        return {
            "measures": dict(sorted(Counter(key[1] for key in keys).items())),
            # The state FIPS code: the two digits before the seat number.
            "states": dict(sorted(Counter(key[0][-4:-2] for key in keys).items())),
        }

    payload = {
        **{
            side: {
                "feed": header["feed"],
                "feed_sha256": header["feed_sha256"],
                "registry_version": header["registry_version"],
                "district_rows": len(rows),
            }
            for side, header, rows in (
                ("before", before_header, before),
                ("after", after_header, after),
            )
        },
        "matched": len(matched),
        "ratio": {
            "median": statistics.median(values),
            "p5": twentieths[0],
            "p95": twentieths[-1],
            "lowest": [ratios[0][0], *ratios[0][1]],
            "highest": [ratios[-1][0], *ratios[-1][1]],
        },
        "before_only": by_measure_and_state(set(before) - set(after)),
        "after_only": by_measure_and_state(set(after) - set(before)),
    }
    Path(out_path).write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({key: payload[key] for key in ("matched", "ratio")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
