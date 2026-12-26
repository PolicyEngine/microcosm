"""Cut the committed result files down to what the tables use.

``fit.py``, ``support.py`` and ``retest_fit.py`` write more than the README and
its tables need. This keeps their stamps, checks and results, drops the columns
and cells that no table prints, and puts each row on one line. It changes no
number, and running it twice changes nothing.

    python trim_outputs.py
"""

from __future__ import annotations

import json
from pathlib import Path

import donor

OUT = donor.HERE.parent / "outputs"
NOTE = (
    "scripts/trim_outputs.py left out the columns and cells that no table "
    "prints. The script that made this file writes them all."
)
CELL = (
    "children",
    "cell",
    "source_households",
    "source_household_ess",
    "positive_contributors",
    "contribution_cv",
    "maximum_single_donor_dollar_share",
    "structural_zero",
    "largest_source_share",
    "share_of_families",
    "mean_parents_wages_nis_a_month",
)
CELLS = "families_by_children_and_wages"


def lines(value: object, depth: int = 0, width: int = 480) -> str:
    """JSON with every value that fits on one line kept on one line."""

    flat = json.dumps(value, ensure_ascii=False, default=float)
    if not value or not isinstance(value, dict | list) or (depth and len(flat) < width):
        return flat
    pad = " " * (depth + 1)
    if isinstance(value, dict):
        parts = [f"{json.dumps(k)}: {lines(v, depth + 1)}" for k, v in value.items()]
        left, right = "{}"
    else:
        parts = [lines(v, depth + 1) for v in value]
        left, right = "[]"
    inside = ",\n".join(pad + part for part in parts)
    return f"{left}\n{inside}\n{' ' * depth}{right}"


def write(path: Path, value: dict) -> None:
    text = lines(value) + "\n"
    assert json.loads(text) == json.loads(json.dumps(value, default=float))
    path.write_text(text)


def only(rows: list[dict], names: tuple[str, ...]) -> list[dict]:
    return [{name: row[name] for name in names} for row in rows]


def main() -> None:
    for name in json.loads((OUT / "runs.json").read_text())["runs"]:
        path = OUT / f"fit-{name}.json"
        fit = json.loads(path.read_text())
        fit["totals"] = only(
            fit["totals"], ("id", "published", "start", "fitted", "relative_error")
        )
        if name in ("no_cap", "thinned"):
            large = [r for r in fit[CELLS] if r["children"] in ("4", "5", "6+", "7+")]
            fit[CELLS] = only(large, CELL)
        else:
            fit.pop(CELLS, None)
            fit.pop("large_family_concentration", None)
        write(path, fit | {"trimmed": NOTE})

    path = OUT / "support.json"
    support = json.loads(path.read_text())
    support.pop(CELLS, None)
    support["totals"] = only(
        support["totals"],
        (
            "id",
            "role",
            "published",
            "estimate",
            "published_over_start",
            "source_households",
            "effective_source_households",
        ),
    )
    write(path, support | {"trimmed": NOTE})

    path = OUT / "retest-fit.json"
    fit = json.loads(path.read_text())
    for draw in fit["draws"]:
        draw["totals"] = only(draw["totals"], ("id", "relative_error"))
        draw[CELLS] = only(draw[CELLS], CELL)
    write(path, fit | {"trimmed": NOTE})


if __name__ == "__main__":
    main()
