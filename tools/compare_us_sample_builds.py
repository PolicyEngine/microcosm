"""Compare the builds two ``route_a.sh --sample`` runs left on the same sample.

Not written yet: it writes an empty report. The tests in
``packages/microcosm-build/tests/engine_free/us/test_compare_us_sample_builds.py``
describe it.
"""

from __future__ import annotations

import json
from pathlib import Path

IGNORED_FIELDS: tuple = ()
IGNORED_KEY_NAMES: tuple[str, ...] = ()
IGNORED_KEY_SUFFIXES: tuple[str, ...] = ()


def main(argv: list[str]) -> int:
    out = Path(argv[argv.index("--out") + 1])
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "verdict": None,
        "exit_code": 2,
        "refusals": [],
        "warnings": [],
        "before": {},
        "after": {},
        "tolerance": {},
        "files": {},
        "ignored_differences": [],
        "summary": {},
    }
    (out / "comparison.json").write_text(json.dumps(report))
    (out / "comparison.md").write_text("")
    return 2
