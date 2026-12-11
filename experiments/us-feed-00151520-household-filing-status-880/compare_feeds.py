"""Record the eight-pair addition to the Chronicle 00151520 US feed (microcosm#880).

Usage:
    uv run python experiments/us-feed-00151520-household-filing-status-880/compare_feeds.py \\
        <new feed jsonl> <out dir>

The merge of microcosm#1610 into main adds the eight household-type and
filing-status pairs of microcosm#880 to main's scope at the same Chronicle
commit. This removes only those pairs' rows from the new feed, keeping every
other line's bytes and order, and requires the result to be main's pinned feed:
its digest and row count must be those of main's pin (``PREVIOUS_PIN``). Equal
SHA-256 digests mean the retained lines are the previous feed byte for byte, so
the previous file is not needed. It writes ``compare.json`` (the shape of
``experiments/us-feed-household-filing-status-880/compare.json``, which
``test_us_esi_premiums.py`` follows) and ``added_rows.json`` (each added key
with its source, record set and period).
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

#: Main's pin before the merge: Chronicle 00151520 (microcosm#1760).
PREVIOUS_PIN = {
    "name": "consumer_facts_us_0015152.jsonl",
    "sha256": "6742db9372cbe67247a87ef45403380d062f6fee9c6b0206cd635f0eeb67e5b5",
    "rows": 64347,
}
NEW_PAIRS = {
    **{
        (f"census_acs.acs1_2024.{table}.{geography}", "calendar_year", "2024"): (
            "census_acs"
        )
        for table in ("b11001", "b11003")
        for geography in ("national", "state")
    },
    **{
        (f"irs_soi.ty2023.table_1_3.filing_status_{measure}", "tax_year", "2023"): (
            "irs_soi"
        )
        for measure in ("returns", "agi", "ctc_returns", "ctc_amount")
    },
}
ANCHOR_RECORD_SETS = {
    f"bea_nipa.cy{year}.private_group_health_insurance" for year in (2023, 2024, 2025)
}


def anchor(fact: dict) -> dict:
    return {
        "value": fact["value"],
        "source_sha256": fact["source"]["source_sha256"],
    }


def main() -> None:
    new_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    new_digest, retained_digest = hashlib.sha256(), hashlib.sha256()
    keys: set[str] = set()
    added: list[dict] = []
    anchors: dict[str, dict] = {}
    new_count = retained_count = 0
    with new_path.open("rb") as stream:
        for line in stream:
            fact = json.loads(line)
            new_digest.update(line)
            new_count += 1
            key = fact["aggregate_fact_key"]
            if key in keys:
                raise ValueError(f"Repeated aggregate key: {key}")
            keys.add(key)
            record_set = fact["layout"]["record_set_id"]
            period = fact["period"]
            pair = (record_set, period["type"], str(period["value"]))
            if pair in NEW_PAIRS:
                source = fact["source"]["source_name"]
                if source != NEW_PAIRS[pair]:
                    raise ValueError(f"Unreviewed source for added pair: {pair}")
                added.append(
                    {
                        "aggregate_fact_key": key,
                        "source_name": source,
                        "record_set_id": record_set,
                        "period": {"type": period["type"], "value": period["value"]},
                    }
                )
                continue
            retained_digest.update(line)
            retained_count += 1
            if record_set in ANCHOR_RECORD_SETS:
                if record_set in anchors:
                    raise ValueError(f"Two rows of anchor {record_set}")
                anchors[record_set] = anchor(fact)
    if retained_digest.hexdigest() != PREVIOUS_PIN["sha256"]:
        raise ValueError("The retained rows are not the previous pinned feed")
    if retained_count != PREVIOUS_PIN["rows"]:
        raise ValueError("The retained rows are not the previous feed's count")
    if set(anchors) != ANCHOR_RECORD_SETS:
        raise ValueError("A B4923C anchor is missing")
    if {(row["record_set_id"]) for row in added} != {p[0] for p in NEW_PAIRS}:
        raise ValueError("A reviewed pair added no row")
    added.sort(key=lambda row: row["aggregate_fact_key"])
    new_feed = {"name": new_path.name, "sha256": new_digest.hexdigest()}
    compare = {
        "feeds": {
            "old": {"name": PREVIOUS_PIN["name"], "sha256": PREVIOUS_PIN["sha256"]},
            "new": new_feed,
        },
        "rows": {
            "old_rows": retained_count,
            "new_rows": new_count,
            "keys_only_in_old": [],
            "keys_only_in_new": [row["aggregate_fact_key"] for row in added],
            "changed_rows": 0,
            "changed_fields": {},
            "retained_bytes_equal_old_feed": True,
            "retained_sha256": retained_digest.hexdigest(),
        },
        # The retained rows are the previous feed's bytes, so each anchor is
        # the same row on both sides.
        "anchors": {
            record_set: {"old": anchors[record_set], "new": anchors[record_set]}
            for record_set in sorted(ANCHOR_RECORD_SETS)
        },
    }
    added_rows = {
        "compare_report": "compare.json",
        "new_feed": new_feed,
        "row_count": len(added),
        "by_source": dict(sorted(Counter(r["source_name"] for r in added).items())),
        "by_record_set": dict(
            sorted(Counter(r["record_set_id"] for r in added).items())
        ),
        "rows": added,
    }
    (out_dir / "compare.json").write_text(json.dumps(compare, indent=1) + "\n")
    (out_dir / "added_rows.json").write_text(json.dumps(added_rows, indent=1) + "\n")
    print(
        f"{retained_count} retained rows are the previous pin; {len(added)} added rows"
    )


if __name__ == "__main__":
    main()
