"""List the ESI premium anchor rows of the feed before and after a re-pin.

Usage:
    uv run python experiments/us-feed-13294b93/list_anchor_rows.py \\
        <old feed jsonl> <new feed jsonl> <out.json>

The re-pin to Chronicle 13294b93 (microcosm#1760) drops, restates and adds
rows, so ``compare_feeds.py`` (experiments/us-feed-agi-age-labels) cannot
show that it kept the feed's rows. The employer premium anchor of the ESI
premiums stage needs less than that: the three BEA NIPA Table 7.8 facts
(series B4923C) must be in the new feed with the values, periods and source
file they had. This reads those rows out of both feeds and writes them side
by side, with each feed's digest and row count.
``test_the_committed_feed_pin_banks_the_anchor`` reads the result.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from microcosm.build.us_runtime.esi_premiums import EMPLOYER_PREMIUM_ANCHOR


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def anchor_rows(path: str, record_sets: frozenset[str]) -> tuple[int, list[dict]]:
    """The feed's row count and every row in one of the anchor record sets."""

    count = 0
    rows = []
    for line in open(path, "rb"):
        count += 1
        row = json.loads(line)
        if row["layout"]["record_set_id"] in record_sets:
            rows.append(
                {
                    "record_set_id": row["layout"]["record_set_id"],
                    "aggregate_fact_key": row["aggregate_fact_key"],
                    "period": row["period"],
                    "value": row["value"],
                    "source_name": row["source"]["source_name"],
                    "source_sha256": row["source"]["source_sha256"],
                }
            )
    return count, sorted(rows, key=lambda row: row["record_set_id"])


def main() -> int:
    old_path, new_path, out_path = sys.argv[1:4]
    template = EMPLOYER_PREMIUM_ANCHOR["feed_record_set"]
    record_sets = frozenset(
        template.format(year=year) for year in EMPLOYER_PREMIUM_ANCHOR["values"]
    )
    feeds, rows = {}, {}
    for side, path in (("old", old_path), ("new", new_path)):
        count, rows[side] = anchor_rows(path, record_sets)
        feeds[side] = {
            "name": Path(path).name,
            "sha256": file_sha256(path),
            "rows": count,
        }
    payload = {
        "anchor_record_sets": sorted(record_sets),
        "feeds": feeds,
        "rows": rows,
    }
    Path(out_path).write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({"feeds": feeds, "same": rows["old"] == rows["new"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
