"""The rows that the merge of the two feed scopes adds (microcosm#1528, microcosm#1760).

Usage:
    uv run python experiments/us-feed-e24e290e-census-age-bands/compare_rows.py \\
        <old feed jsonl> <new feed jsonl> <out.json>

Parts 1 and 2 of ``experiments/us-feed-agi-age-labels/compare_feeds.py``: the
rows joined on ``aggregate_fact_key``, and the feed labels. It compiles
nothing. ``test_us_esi_premiums.py`` reads only ``feeds`` and ``rows``, and
``test_us_target_sets.py`` pins the national compile of the new feed (27,340
targets, ``0556df040b7f``, the same as on the old feed).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_COMPARE_FEEDS = (
    Path(__file__).resolve().parent.parent
    / "us-feed-agi-age-labels"
    / "compare_feeds.py"
)


def _compare_feeds():
    spec = importlib.util.spec_from_file_location("compare_feeds", _COMPARE_FEEDS)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> int:
    old_path, new_path, out_path = sys.argv[1:4]
    compare_feeds = _compare_feeds()
    old_rows = compare_feeds.load_rows(old_path)
    new_rows = compare_feeds.load_rows(new_path)
    report = {
        "feeds": {
            "old": {
                "name": Path(old_path).name,
                "sha256": compare_feeds.file_sha256(old_path),
            },
            "new": {
                "name": Path(new_path).name,
                "sha256": compare_feeds.file_sha256(new_path),
            },
        },
        "rows": compare_feeds.compare_rows(old_rows, new_rows),
        "feed_label_variants": {
            "old": compare_feeds.feed_label_variants(old_rows),
            "new": compare_feeds.feed_label_variants(new_rows),
        },
    }
    Path(out_path).write_text(json.dumps(report, indent=1, default=str) + "\n")
    summary = {
        key: value
        for key, value in report["rows"].items()
        if key
        not in {
            "keys_only_in_new",
            "label_and_other_changes",
            "record_set_spec_hash_changes",
        }
    }
    summary["keys_only_in_new"] = len(report["rows"]["keys_only_in_new"])
    print(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
